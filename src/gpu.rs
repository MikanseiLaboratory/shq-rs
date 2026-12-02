//! Optional GPU planes-to-RGBA conversion.
//!
//! [`GpuColorConverter`] evaluates the CPU kernel of [`crate::picture_to_rgba`] in a WGSL
//! compute shader. The shader is deliberately written with 32-bit integer arithmetic only
//! — the same multiply-high, shift, add and clamp — so its bytes are required to match the
//! CPU's exactly, not approximately. `tests/gpu.rs` runs both over every layout, both
//! colour ranges, and odd and even sizes, and compares the buffers byte for byte.
//!
//! # Lifetime of the resources
//!
//! One converter owns one device, one pipeline and one set of buffers. A frame is uploaded
//! with `Queue::write_buffer`, converted, copied into a reusable readback buffer and mapped
//! once. A later frame of the same or a smaller size reuses all of it; only a larger frame
//! reallocates, and the cached bind group is rebuilt then. This mirrors the structure of
//! `vmx-rs`: context initialised once, pipeline created once, staging buffer reused.
//!
//! [`ColorConverter`] is the convenience wrapper: it tries the GPU, falls back to the CPU
//! when there is no adapter, and falls back again for a frame if a device operation fails.
//! The plain CPU function remains the crate's default path; nothing here runs unless the
//! `wgpu` feature is enabled and the caller constructs a converter.

use std::borrow::Cow;
use std::sync::mpsc;

use crate::color::{self, ColorRange, Geometry};
use crate::{Error, Picture};

/// The alignment `Queue::write_buffer` requires, in bytes.
const COPY_ALIGN: usize = 4;

/// The `wgpu` device, pipeline and buffers one converter reuses.
pub struct GpuColorConverter {
    /// The logical device.
    device: wgpu::Device,

    /// The queue commands are submitted to.
    queue: wgpu::Queue,

    /// The pipeline's bind group layout.
    bind_group_layout: wgpu::BindGroupLayout,

    /// The compute pipeline, created once.
    pipeline: wgpu::ComputePipeline,

    /// The per-frame uniform parameters.
    params: wgpu::Buffer,

    /// The four plane buffers, in Y, Cb, Cr, A order.
    planes: [wgpu::Buffer; 4],

    /// The size of each plane buffer, in bytes.
    plane_sizes: [u64; 4],

    /// The RGBA result, written by the shader and copied to the staging buffer.
    output: wgpu::Buffer,

    /// The size of the output buffer, in bytes.
    output_size: u64,

    /// The CPU-mappable readback buffer, reused frame to frame.
    staging: wgpu::Buffer,

    /// The bind group for the current buffer generation, rebuilt after a reallocation.
    bind_group: Option<wgpu::BindGroup>,

    /// A small description of the adapter the converter runs on.
    adapter: GpuAdapterInfo,
}

/// What kind of device the converter was created on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    /// The adapter's name as the driver reports it.
    pub name: String,

    /// The backend, such as `Dx12` or `Vulkan`.
    pub backend: String,

    /// The device class, such as `DiscreteGpu`.
    pub device_type: String,

    /// The driver description, if the backend supplies one.
    pub driver: String,
}

impl GpuAdapterInfo {
    /// Builds the description from a `wgpu` adapter.
    fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();

        Self {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver,
        }
    }
}

impl std::fmt::Display for GpuAdapterInfo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} [{} {}]",
            self.name, self.backend, self.device_type
        )?;

        if !self.driver.is_empty() {
            write!(formatter, " driver={}", self.driver)?;
        }

        Ok(())
    }
}

/// Why a [`GpuColorConverter`] could not be created.
#[derive(Debug, thiserror::Error)]
pub enum GpuInitError {
    /// No adapter matched the requested backends.
    #[error("no wgpu adapter was found ({reason}); adapters enumerated: {enumerated}")]
    NoAdapter {
        /// The last `request_adapter` error, or the reason the fallback was not attempted.
        reason: String,

        /// Every adapter `enumerate_adapters` returned, or `none`.
        enumerated: String,
    },

    /// An adapter was found but a device could not be created from it.
    #[error("wgpu could not create a device: {0}")]
    Device(String),
}

/// Why a GPU conversion failed.
#[derive(Debug, thiserror::Error)]
pub enum GpuConvertError {
    /// The picture is not convertible for the reasons the CPU path rejects it.
    #[error(transparent)]
    Invalid(#[from] Error),

    /// The device could not be polled to completion.
    #[error("the GPU device could not be polled: {0}")]
    Poll(String),

    /// The readback buffer could not be mapped.
    #[error("the GPU readback buffer could not be mapped: {0}")]
    Map(String),

    /// The readback mapping failed.
    #[error("the GPU readback failed: {0}")]
    Readback(String),

    /// A cached resource unexpectedly disappeared.
    #[error("a GPU resource is missing: {0}")]
    Resource(&'static str),

    /// The caller-provided output buffer is too short.
    #[error("the RGBA output buffer is shorter than width × height × 4")]
    ShortBuffer,
}

/// Lists every adapter `wgpu` reports on this machine, without creating a device.
///
/// The strings are exactly what [`GpuAdapterInfo`] describes, so the caller can print the
/// enumeration when [`GpuColorConverter::new`] fails, or report which device was picked.
#[must_use]
pub fn enumerate_adapters() -> Vec<GpuAdapterInfo> {
    let backends = wgpu::Backends::all();
    let instance = new_instance(backends);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));

    adapters.iter().map(GpuAdapterInfo::from_adapter).collect()
}

/// A one-line report of every adapter, for error messages and benches; `none` when empty.
#[must_use]
pub fn adapter_report() -> String {
    let adapters = enumerate_adapters();

    if adapters.is_empty() {
        return "none".to_owned();
    }

    adapters
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// The backends a headless conversion prefers, in the order it tries them.
fn primary_backends() -> wgpu::Backends {
    if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::PRIMARY | wgpu::Backends::GL
    }
}

/// Creates an instance for the given backends.
fn new_instance(backends: wgpu::Backends) -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

/// Tries one backend set and power preference for an adapter.
fn try_adapter(
    backends: wgpu::Backends,
    fallback: bool,
    power: wgpu::PowerPreference,
) -> Result<wgpu::Adapter, String> {
    let instance = new_instance(backends);

    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: power,
        force_fallback_adapter: fallback,
        compatible_surface: None,
        ..Default::default()
    }))
    .map_err(|error| error.to_string())
}

impl GpuColorConverter {
    /// Creates the converter on the best adapter available.
    ///
    /// The search is: the native high-performance backend (DX12 on Windows, Vulkan/Metal
    /// elsewhere), then all primary backends including GL, then a software fallback
    /// adapter. The error carries the exact `enumerate_adapters` result when none works.
    ///
    /// # Errors
    ///
    /// Returns [`GpuInitError::NoAdapter`] when no adapter is available and
    /// [`GpuInitError::Device`] when one is found but the device request fails.
    pub fn new() -> Result<Self, GpuInitError> {
        let attempts = [
            (
                primary_backends(),
                false,
                wgpu::PowerPreference::HighPerformance,
            ),
            (
                wgpu::Backends::PRIMARY | wgpu::Backends::GL,
                false,
                wgpu::PowerPreference::HighPerformance,
            ),
            (
                wgpu::Backends::PRIMARY | wgpu::Backends::GL,
                true,
                wgpu::PowerPreference::LowPower,
            ),
        ];
        let mut reason = String::new();

        for (backends, fallback, power) in attempts {
            match try_adapter(backends, fallback, power) {
                Ok(adapter) => {
                    let info = GpuAdapterInfo::from_adapter(&adapter);
                    let (device, queue) = Self::request_device(&adapter)?;

                    return Ok(Self::with_device(device, queue, info));
                }
                Err(error) => reason = error,
            }
        }

        Err(GpuInitError::NoAdapter {
            reason,
            enumerated: adapter_report(),
        })
    }

    /// Creates a converter from an adapter the caller already selected.
    ///
    /// This is the entry point for a host with its own `wgpu` device, such as an application
    /// that already renders. The adapter is used once, as `wgpu` requires.
    ///
    /// # Errors
    ///
    /// Returns [`GpuInitError::Device`] when the device request fails.
    pub fn with_adapter(adapter: &wgpu::Adapter) -> Result<Self, GpuInitError> {
        let info = GpuAdapterInfo::from_adapter(adapter);
        let (device, queue) = Self::request_device(adapter)?;

        Ok(Self::with_device(device, queue, info))
    }

    /// Requests a device with the default limits and no optional features.
    fn request_device(
        adapter: &wgpu::Adapter,
    ) -> Result<(wgpu::Device, wgpu::Queue), GpuInitError> {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("shq-colour"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|error| GpuInitError::Device(error.to_string()))
    }

    /// Builds the pipeline and the initial buffers on a fresh device.
    fn with_device(device: wgpu::Device, queue: wgpu::Queue, adapter: GpuAdapterInfo) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shq-colour"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER)),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shq-colour-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shq-colour-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shq-colour-pipe"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shq-colour-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let plane_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let planes = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(PLANE_LABELS[index]),
                size: COPY_ALIGN as u64,
                usage: plane_usage,
                mapped_at_creation: false,
            })
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shq-rgba"),
            size: COPY_ALIGN as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shq-rgba-readback"),
            size: COPY_ALIGN as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            bind_group_layout,
            pipeline,
            params,
            planes,
            plane_sizes: [COPY_ALIGN as u64; 4],
            output,
            output_size: COPY_ALIGN as u64,
            staging,
            bind_group: None,
            adapter,
        }
    }

    /// The adapter this converter runs on.
    #[must_use]
    pub fn adapter(&self) -> &GpuAdapterInfo {
        &self.adapter
    }

    /// Converts a decoded picture into a fresh RGBA buffer on the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`GpuConvertError`] when the picture is not convertible, when a device
    /// operation fails, or when the readback cannot be mapped.
    pub fn convert(
        &mut self,
        picture: &Picture,
        range: ColorRange,
    ) -> Result<Vec<u8>, GpuConvertError> {
        let geometry = color::geometry(picture)?;
        let length = geometry
            .output_len()
            .ok_or(Error::Invalid("RGBA output size overflows"))?;
        let mut rgba = vec![0u8; length];

        self.convert_into(picture, range, &mut rgba)?;

        Ok(rgba)
    }

    /// Converts a decoded picture into a caller-provided RGBA buffer on the GPU.
    ///
    /// Reusing `rgba` across frames leaves every allocation in this method to wgpu's
    /// staging reuse; only a frame larger than the previous one reallocates the GPU
    /// buffers. Exactly `width × height × 4` bytes are written.
    ///
    /// # Errors
    ///
    /// Returns [`GpuConvertError::ShortBuffer`] when `rgba` is too small, and the errors
    /// [`GpuColorConverter::convert`] reports.
    pub fn convert_into(
        &mut self,
        picture: &Picture,
        range: ColorRange,
        rgba: &mut [u8],
    ) -> Result<(), GpuConvertError> {
        let geometry = color::geometry(picture)?;
        let length = geometry
            .output_len()
            .ok_or(Error::Invalid("RGBA output size overflows"))?;

        if rgba.len() < length {
            return Err(GpuConvertError::ShortBuffer);
        }

        let length = length as u64;

        self.ensure_buffers(picture, length);
        self.upload_planes(picture);
        self.upload_params(picture, geometry, range);
        let submission = self.dispatch(geometry, length)?;
        self.read_back(submission, length, rgba)?;

        Ok(())
    }

    /// Grows the plane, output and staging buffers when the frame needs more room.
    fn ensure_buffers(&mut self, picture: &Picture, output_length: u64) {
        for (index, plane) in picture.planes.iter().enumerate() {
            let needed = aligned_length(plane.data.len());

            if needed > self.plane_sizes[index] {
                self.planes[index] = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(PLANE_LABELS[index]),
                    size: needed,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.plane_sizes[index] = needed;
                self.bind_group = None;
            }
        }

        if output_length > self.output_size {
            let size = aligned_length(output_length as usize);

            self.output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shq-rgba"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shq-rgba-readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.output_size = size;
            self.bind_group = None;
        }
    }

    /// Uploads the visible plane bytes, padding the last word.
    fn upload_planes(&self, picture: &Picture) {
        for (index, plane) in picture.planes.iter().enumerate() {
            write_bytes(&self.queue, &self.planes[index], &plane.data);
        }
    }

    /// Writes the per-frame uniform block.
    fn upload_params(&self, picture: &Picture, geometry: Geometry, range: ColorRange) {
        let stride = |index: usize| u32::try_from(picture.planes[index].stride).unwrap_or(u32::MAX);
        let params = Params {
            width: geometry.width,
            height: geometry.height,
            chroma_width: geometry.chroma_width,
            chroma_mode: geometry.mode.code(),
            range: range.code(),
            has_alpha: u32::from(geometry.has_alpha),
            y_stride: stride(0),
            cb_stride: stride(1),
            cr_stride: stride(2),
            a_stride: stride(3),
            pad0: 0,
            pad1: 0,
        };

        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    /// Records and submits the dispatch.
    fn dispatch(
        &mut self,
        geometry: Geometry,
        length: u64,
    ) -> Result<wgpu::SubmissionIndex, GpuConvertError> {
        if self.bind_group.is_none() {
            let entries = [
                bind(0, &self.params),
                bind(1, &self.planes[0]),
                bind(2, &self.planes[1]),
                bind(3, &self.planes[2]),
                bind(4, &self.planes[3]),
                bind(5, &self.output),
            ];
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shq-colour-bg"),
                layout: &self.bind_group_layout,
                entries: &entries,
            });

            self.bind_group = Some(group);
        }

        let Some(bind_group) = self.bind_group.as_ref() else {
            return Err(GpuConvertError::Resource("bind group"));
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shq-colour"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shq-colour"),
                timestamp_writes: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(geometry.width.div_ceil(8), geometry.height.div_ceil(8), 1);
        }

        encoder.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, length);

        Ok(self.queue.submit(Some(encoder.finish())))
    }

    /// Maps the staging buffer and copies the RGBA bytes out.
    fn read_back(
        &mut self,
        submission: wgpu::SubmissionIndex,
        length: u64,
        rgba: &mut [u8],
    ) -> Result<(), GpuConvertError> {
        let slice = self.staging.slice(0..length);
        let (sender, receiver) = mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| GpuConvertError::Poll(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuConvertError::Map(error.to_string()))?
            .map_err(|error| GpuConvertError::Readback(error.to_string()))?;

        {
            let view = slice
                .get_mapped_range()
                .map_err(|error| GpuConvertError::Map(error.to_string()))?;

            rgba[..length as usize].copy_from_slice(&view[..length as usize]);
        }

        self.staging.unmap();
        Ok(())
    }
}

/// The debug labels of the four plane buffers.
const PLANE_LABELS: [&str; 4] = ["shq-y", "shq-cb", "shq-cr", "shq-alpha"];

/// One frame's uniform block, 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Visible width in pixels.
    width: u32,

    /// Visible height in pixels.
    height: u32,

    /// Visible chroma width in samples.
    chroma_width: u32,

    /// Chroma mode: 0 = 4:2:0, 1 = 4:2:2, 2 = 4:4:4.
    chroma_mode: u32,

    /// Range: 0 = limited, 1 = full.
    range: u32,

    /// Whether the alpha plane is present.
    has_alpha: u32,

    /// Luma row stride in bytes.
    y_stride: u32,

    /// Cb row stride in bytes.
    cb_stride: u32,

    /// Cr row stride in bytes.
    cr_stride: u32,

    /// Alpha row stride in bytes.
    a_stride: u32,

    /// Reserved, so the uniform block is 48 bytes.
    pad0: u32,

    /// Reserved, so the uniform block is 48 bytes.
    pad1: u32,
}

/// A uniform buffer entry.
fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A storage buffer entry.
fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// One bind group entry for a whole buffer.
fn bind<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Rounds a byte length up to the alignment storage bindings and `write_buffer` use.
fn aligned_length(length: usize) -> u64 {
    length.max(1).div_ceil(COPY_ALIGN) as u64 * COPY_ALIGN as u64
}

/// Writes `data` at offset zero, padding the final partial word.
///
/// `Queue::write_buffer` requires a 4-byte multiple; the padding bytes are never read by
/// the shader because it indexes only visible samples.
fn write_bytes(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[u8]) {
    let aligned = data.len() / COPY_ALIGN * COPY_ALIGN;

    if aligned != 0 {
        queue.write_buffer(buffer, 0, &data[..aligned]);
    }

    if aligned != data.len() {
        let mut tail = [0u8; COPY_ALIGN];

        tail[..data.len() - aligned].copy_from_slice(&data[aligned..]);
        queue.write_buffer(buffer, aligned as u64, &tail);
    }
}

/// The WGSL kernel: one invocation per output pixel, integer arithmetic throughout.
const SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    chroma_width: u32,
    chroma_mode: u32,
    range: u32,
    has_alpha: u32,
    y_stride: u32,
    cb_stride: u32,
    cr_stride: u32,
    a_stride: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> luma: array<u32>;
@group(0) @binding(2) var<storage, read> cb_plane: array<u32>;
@group(0) @binding(3) var<storage, read> cr_plane: array<u32>;
@group(0) @binding(4) var<storage, read> alpha_plane: array<u32>;
@group(0) @binding(5) var<storage, read_write> rgba: array<u32>;

fn byte_at(word: u32, index: u32) -> u32 {
    return (word >> ((index % 4u) * 8u)) & 0xFFu;
}

fn luma_at(index: u32) -> u32 {
    return byte_at(luma[index / 4u], index);
}

fn cb_at(index: u32) -> u32 {
    return byte_at(cb_plane[index / 4u], index);
}

fn cr_at(index: u32) -> u32 {
    return byte_at(cr_plane[index / 4u], index);
}

fn alpha_at(index: u32) -> u32 {
    return byte_at(alpha_plane[index / 4u], index);
}

fn multiply_high(a: i32, b: i32) -> i32 {
    return (a * b) >> 16u;
}

fn round_code(value: i32) -> u32 {
    return u32(clamp((value + 8) >> 4u, 0, 255));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;

    if (x >= params.width || y >= params.height) {
        return;
    }

    var chroma_x = x;
    var chroma_y = y;

    if (params.chroma_mode == 0u) {
        chroma_x = x / 2u;
        chroma_y = y / 2u;
    } else if (params.chroma_mode == 1u) {
        chroma_x = x / 2u;
    }

    let y_code = i32(luma_at(y * params.y_stride + x));
    let cb = i32(cb_at(chroma_y * params.cb_stride + chroma_x)) - 128;
    let cr = i32(cr_at(chroma_y * params.cr_stride + chroma_x)) - 128;

    var y0: i32;
    var red_gain: i32;
    var green_cb_gain: i32;
    var green_cr_gain: i32;
    var blue_gain: i32;

    if (params.range == 0u) {
        y0 = multiply_high(max(y_code - 16, 0) << 6u, 19077);
        red_gain = 29372;
        green_cb_gain = 3494;
        green_cr_gain = 8731;
        blue_gain = 34610;
    } else {
        y0 = y_code << 4u;
        red_gain = 25796;
        green_cb_gain = 3069;
        green_cr_gain = 7669;
        blue_gain = 30402;
    }

    let red = y0 + multiply_high(cr << 6u, red_gain);
    let green = y0 - multiply_high(cb << 6u, green_cb_gain) - multiply_high(cr << 6u, green_cr_gain);
    let blue = y0 + multiply_high(cb << 6u, blue_gain);

    var alpha = 255u;
    if (params.has_alpha == 1u) {
        alpha = alpha_at(y * params.a_stride + x);
    }

    let packed = round_code(red) | (round_code(green) << 8u) | (round_code(blue) << 16u) | (alpha << 24u);
    rgba[y * params.width + x] = packed;
}
"#;

/// The GPU-or-CPU colour path.
///
/// [`ColorConverter::new`] prefers the GPU when there is an adapter and falls back to the
/// CPU when there is not. A GPU operation that fails for a frame falls back to the CPU
/// kernel for that frame, so the colour path always produces an answer. The plain
/// [`crate::picture_to_rgba`] function is the crate's default and never touches wgpu.
pub enum ColorConverter {
    /// The CPU kernel.
    Cpu,

    /// The GPU compute path.
    Gpu(Box<GpuColorConverter>),
}

impl ColorConverter {
    /// Tries the GPU first and silently falls back to the CPU when no adapter works.
    #[must_use]
    pub fn new() -> Self {
        match GpuColorConverter::new() {
            Ok(gpu) => Self::Gpu(Box::new(gpu)),
            Err(_) => Self::Cpu,
        }
    }

    /// The CPU kernel, with no GPU attempt.
    #[must_use]
    pub const fn cpu() -> Self {
        Self::Cpu
    }

    /// The GPU path, failing if no adapter works.
    ///
    /// # Errors
    ///
    /// Returns the error [`GpuColorConverter::new`] reports.
    pub fn gpu() -> Result<Self, GpuInitError> {
        GpuColorConverter::new().map(|gpu| Self::Gpu(Box::new(gpu)))
    }

    /// Whether the GPU path was obtained.
    #[must_use]
    pub const fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    /// A short name for the active path: the adapter description on the GPU, `cpu` on the
    /// CPU.
    #[must_use]
    pub fn backend_name(&self) -> String {
        match self {
            Self::Cpu => "cpu".to_owned(),
            Self::Gpu(gpu) => gpu.adapter.to_string(),
        }
    }

    /// Converts a decoded picture to RGBA, on the GPU when one was obtained.
    ///
    /// # Errors
    ///
    /// Returns the CPU path's [`Error::Invalid`] when the picture is not convertible. A GPU
    /// failure is not reported: it falls back to the CPU for that frame.
    pub fn convert(&mut self, picture: &Picture, range: ColorRange) -> Result<Vec<u8>, Error> {
        match self {
            Self::Cpu => crate::picture_to_rgba(picture, range),
            Self::Gpu(gpu) => match gpu.convert(picture, range) {
                Ok(rgba) => Ok(rgba),
                Err(_) => crate::picture_to_rgba(picture, range),
            },
        }
    }
}

impl Default for ColorConverter {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ColorConverter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ColorConverter")
            .field("backend", &self.backend_name())
            .finish()
    }
}
