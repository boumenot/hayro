use alloc::boxed::Box;
use alloc::vec::Vec;

use super::bitplane::{BitPlaneDecodeBuffers, BitPlaneDecodeContext};
use super::build::{CodeBlock, Decomposition, Layer, Precinct, Segment, SubBand, SubBandType};
use super::codestream::{ComponentInfo, Header, QuantizationStyle, WaveletTransform};
use super::idwt::IDWTOutput;
use super::progression::{ProgressionData, progression_iterator};
use super::rect::IntRect;
use super::tag_tree::TagNode;
use super::tile::{ComponentTile, ResolutionTile, Tile};
use super::{ComponentData, bitplane, build, idwt, mct, segment, tile};
use crate::cancel::Cancel;
use crate::error::{DecodingError, Result, TileError, ValidationError, bail};
use crate::j2c::segment::MAX_BITPLANE_COUNT;
use crate::math::{Level, SimdBuffer, dispatch};
use crate::reader::BitReader;
use core::ops::Range;

/// A decoder context for decoding JPEG2000 images.
#[derive(Default)]
pub struct DecoderContext<'a> {
    tile_decode_context: TileDecodeContext,
    pub(crate) channel_data: Vec<ComponentData>,
    storage: DecompositionStorage<'a>,
}

impl DecoderContext<'_> {
    fn reset(
        &mut self,
        header: &Header,
        initial_tile: &Tile<'_>,
        cancel: Cancel<'_>,
    ) -> Result<()> {
        self.storage.reset();

        self.channel_data.clear();
        let sample_count = (header.size_data.image_width() as usize)
            .checked_mul(header.size_data.image_height() as usize)
            .ok_or(ValidationError::ImageTooLarge)?;
        // TODO: SIMD Buffers should be reused across runs!
        for info in &initial_tile.component_infos {
            cancel.check()?;

            self.channel_data.push(ComponentData {
                container: SimdBuffer::zeros(sample_count),
                bit_depth: info.size_info.precision,
                is_signed: info.size_info.is_signed,
            });
        }

        Ok(())
    }

    /// Free tile scratch buffers that are too large to be worth keeping for reuse,
    /// so they don't add to the peak memory while the caller converts the output.
    fn release_large_scratch_buffers(&mut self) {
        // 4 MB of `f32`s; smaller buffers are cheap to keep and reuse.
        const MAX_RETAINED: usize = 1 << 20;

        fn release(buf: &mut Vec<f32>) {
            if buf.capacity() > MAX_RETAINED {
                *buf = Vec::new();
            }
        }

        release(&mut self.storage.coefficients);
        release(&mut self.tile_decode_context.idwt_output.coefficients);
        release(&mut self.tile_decode_context.idwt_scratch_buffer);
        release(&mut self.tile_decode_context.idwt_row_buffer);
    }
}

pub(crate) fn decode<'a>(
    data: &'a [u8],
    header: &'a Header,
    ctx: &mut DecoderContext<'a>,
    cancel: Cancel<'_>,
) -> Result<()> {
    let mut reader = BitReader::new(data);
    let tiles = tile::parse(&mut reader, header)?;

    if tiles.is_empty() {
        bail!(TileError::Invalid);
    }

    ctx.reset(header, &tiles[0], cancel)?;

    for tile in &tiles {
        cancel.check()?;

        let progression_iterator = progression_iterator(tile, header)?;

        decode_tile(
            tile,
            header,
            progression_iterator,
            &mut ctx.tile_decode_context,
            &mut ctx.channel_data,
            &mut ctx.storage,
            cancel,
        )?;

        if tile.mct {
            mct::apply_inverse(&mut ctx.channel_data, tile, header, cancel)?;
        }
    }

    ctx.release_large_scratch_buffers();
    apply_level_shift(&mut ctx.channel_data, cancel)?;

    Ok(())
}

#[derive(Clone)]
pub(crate) struct TileDecompositions {
    pub(crate) first_ll_sub_band: usize,
    pub(crate) decompositions: Range<usize>,
    pub(crate) coefficient_count: usize,
}

impl TileDecompositions {
    pub(crate) fn sub_band_iter(
        &self,
        resolution: u8,
        decompositions: &[Decomposition],
    ) -> SubBandIter {
        let indices = if resolution == 0 {
            [
                self.first_ll_sub_band,
                self.first_ll_sub_band,
                self.first_ll_sub_band,
            ]
        } else {
            decompositions[self.decompositions.clone()][resolution as usize - 1].sub_bands
        };

        SubBandIter {
            next_idx: 0,
            indices,
            resolution,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SubBandIter {
    resolution: u8,
    next_idx: usize,
    indices: [usize; 3],
}

impl Iterator for SubBandIter {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        let value = if self.resolution == 0 {
            if self.next_idx > 0 {
                None
            } else {
                Some(self.indices[0])
            }
        } else if self.next_idx >= self.indices.len() {
            None
        } else {
            Some(self.indices[self.next_idx])
        };

        self.next_idx += 1;

        value
    }
}

#[derive(Default)]
pub(crate) struct DecompositionStorage<'a> {
    pub(crate) segments: Vec<Segment<'a>>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) code_blocks: Vec<CodeBlock>,
    pub(crate) precincts: Vec<Precinct>,
    pub(crate) tag_tree_nodes: Vec<TagNode>,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) sub_bands: Vec<SubBand>,
    pub(crate) decompositions: Vec<Decomposition>,
    pub(crate) tile_decompositions: Vec<TileDecompositions>,
}

impl DecompositionStorage<'_> {
    fn reset(&mut self) {
        self.segments.clear();
        self.layers.clear();
        self.code_blocks.clear();
        self.precincts.clear();
        self.sub_bands.clear();
        self.decompositions.clear();
        self.tile_decompositions.clear();
        self.tag_tree_nodes.clear();
    }
}

#[derive(Default)]
pub(crate) struct TileDecodeContext {
    pub(crate) idwt_output: IDWTOutput,
    pub(crate) idwt_row_buffer: Vec<f32>,
    pub(crate) idwt_scratch_buffer: Vec<f32>,
    // With `threads`, each worker owns its tier-1 state instead.
    #[cfg_attr(feature = "threads", allow(dead_code))]
    pub(crate) bit_plane_decode_context: BitPlaneDecodeContext,
    #[cfg_attr(feature = "threads", allow(dead_code))]
    pub(crate) bit_plane_decode_buffers: BitPlaneDecodeBuffers,
}

pub(crate) fn output_rect(
    tile: &Tile<'_>,
    component_info: &ComponentInfo,
    header: &Header,
) -> IntRect {
    let size_data = &header.size_data;
    let (scale_x, scale_y) = size_data.output_scale(&component_info.size_info);

    let rect = ResolutionTile::new(
        ComponentTile::new(tile, component_info),
        component_info.num_resolution_levels() - 1 - header.skipped_resolution_levels,
    )
    .rect;

    let output_x = |x: u32| {
        x.saturating_mul(scale_x)
            .saturating_sub(size_data.image_x_offset())
            .min(size_data.image_width())
    };

    let output_y = |y: u32| {
        y.saturating_mul(scale_y)
            .saturating_sub(size_data.image_y_offset())
            .min(size_data.image_height())
    };

    // The first sample of a subsampled component also covers the image area before it.
    let x0 = if tile.rect.x0 == size_data.image_area_x_offset {
        0
    } else {
        output_x(rect.x0)
    };

    let y0 = if tile.rect.y0 == size_data.image_area_y_offset {
        0
    } else {
        output_y(rect.y0)
    };

    IntRect::from_ltrb(x0, y0, output_x(rect.x1), output_y(rect.y1))
}

fn decode_tile<'a, 'b>(
    tile: &'b Tile<'a>,
    header: &Header,
    progression_iterator: Box<dyn Iterator<Item = ProgressionData> + '_>,
    tile_ctx: &mut TileDecodeContext,
    channel_data: &mut [ComponentData],
    storage: &mut DecompositionStorage<'a>,
    cancel: Cancel<'_>,
) -> Result<()> {
    storage.reset();

    build::build(tile, storage, header.skipped_resolution_levels, cancel)?;
    segment::parse(tile, progression_iterator, header, storage, cancel)?;

    for (idx, component_info) in tile.component_infos.iter().enumerate() {
        cancel.check()?;

        if idx > 0 {
            let count = storage.tile_decompositions[idx].coefficient_count;
            storage.coefficients[..count].fill(0.0);
        }
        decode_component_tile_bit_planes(idx, tile, tile_ctx, storage, header, cancel)?;
        idwt::apply(
            storage,
            tile_ctx,
            idx,
            header,
            component_info.wavelet_transform(),
            cancel,
        )?;
        // MCT is deferred until all components are stored so IDWT buffers can be reused.
        store(
            tile,
            header,
            tile_ctx,
            &mut channel_data[idx],
            component_info,
            cancel,
        )?;
    }

    Ok(())
}

#[cfg(not(feature = "threads"))]
fn decode_component_tile_bit_planes<'a>(
    component_idx: usize,
    tile: &Tile<'a>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    header: &Header,
    cancel: Cancel<'_>,
) -> Result<()> {
    let component_info = &tile.component_infos[component_idx];

    for resolution in 0..component_info.num_resolution_levels() - header.skipped_resolution_levels {
        let tile_composition = &storage.tile_decompositions[component_idx];
        let sub_band_iter = tile_composition.sub_band_iter(resolution, &storage.decompositions);

        for sub_band_idx in sub_band_iter {
            decode_sub_band_bitplanes(
                sub_band_idx,
                resolution,
                component_info,
                tile_ctx,
                storage,
                header,
                cancel,
            )?;
        }
    }

    Ok(())
}

// Each row of code blocks in a sub-band covers its own band of rows in the coefficient buffer,
// so the rows can be decoded concurrently without sharing mutable state.
#[cfg(feature = "threads")]
fn decode_component_tile_bit_planes<'a>(
    component_idx: usize,
    tile: &Tile<'a>,
    _tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    header: &Header,
    cancel: Cancel<'_>,
) -> Result<()> {
    let mut coefficients = core::mem::take(&mut storage.coefficients);
    let result = decode_component_parallel(
        component_idx,
        tile,
        &mut coefficients,
        storage,
        header,
        cancel,
    );
    storage.coefficients = coefficients;

    result
}

#[cfg(feature = "threads")]
struct CodeBlockRowTask<'s> {
    band: &'s mut [f32],
    band_y0: u32,
    sub_band_x0: u32,
    stride: usize,
    params: SubBandParams,
    code_blocks: Range<usize>,
}

#[cfg(feature = "threads")]
fn decode_component_parallel(
    component_idx: usize,
    tile: &Tile<'_>,
    coefficients: &mut [f32],
    storage: &DecompositionStorage<'_>,
    header: &Header,
    cancel: Cancel<'_>,
) -> Result<()> {
    use rayon::prelude::*;

    let component_info = &tile.component_infos[component_idx];
    let irreversible = component_info.wavelet_transform() == WaveletTransform::Irreversible97;
    let code_block_style = &component_info.coding_style.parameters.code_block_style;
    let tile_decompositions = &storage.tile_decompositions[component_idx];

    let mut sub_bands = Vec::new();
    for resolution in 0..component_info.num_resolution_levels() - header.skipped_resolution_levels {
        for sub_band_idx in tile_decompositions.sub_band_iter(resolution, &storage.decompositions) {
            sub_bands.push((sub_band_idx, resolution));
        }
    }
    sub_bands.sort_by_key(|(idx, _)| storage.sub_bands[*idx].coefficients.start);

    let mut code_blocks = Vec::new();
    let mut tasks = Vec::new();
    let mut rest = coefficients;
    let mut rest_offset = 0;

    for (sub_band_idx, resolution) in sub_bands {
        let sub_band = &storage.sub_bands[sub_band_idx];
        let params = sub_band_params(sub_band, resolution, component_info)?;
        let range = sub_band.coefficients.clone();
        let skip = range
            .start
            .checked_sub(rest_offset)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let (_, tail) = core::mem::take(&mut rest).split_at_mut(skip);
        let (mut sub_band_rest, tail) = tail.split_at_mut(range.len());
        rest = tail;
        rest_offset = range.end;

        let first = code_blocks.len();
        // Coefficients start out zeroed, which is what an empty code block decodes to.
        code_blocks.extend(
            sub_band
                .precincts
                .clone()
                .flat_map(|idx| storage.precincts[idx].code_blocks.clone())
                .filter(|idx| storage.code_blocks[*idx].number_of_coding_passes != 0),
        );
        code_blocks[first..].sort_by_key(|idx| {
            let rect = storage.code_blocks[*idx].rect;
            (rect.y0, rect.x0)
        });

        let stride = sub_band.rect.width() as usize;
        let mut rest_y0 = sub_band.rect.y0;
        let mut start = first;

        while start < code_blocks.len() {
            let y0 = storage.code_blocks[code_blocks[start]].rect.y0;
            let mut end = start;
            let mut y1 = y0;
            while end < code_blocks.len() && storage.code_blocks[code_blocks[end]].rect.y0 == y0 {
                y1 = y1.max(storage.code_blocks[code_blocks[end]].rect.y1);
                end += 1;
            }

            let skip_rows = y0
                .checked_sub(rest_y0)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?;
            let (_, tail) =
                core::mem::take(&mut sub_band_rest).split_at_mut(skip_rows as usize * stride);
            let (band, tail) = tail.split_at_mut((y1 - y0) as usize * stride);
            sub_band_rest = tail;
            rest_y0 = y1;

            tasks.push(CodeBlockRowTask {
                band,
                band_y0: y0,
                sub_band_x0: sub_band.rect.x0,
                stride,
                params,
                code_blocks: start..end,
            });

            start = end;
        }
    }

    let level = Level::new();
    let code_blocks = &code_blocks;

    tasks.into_par_iter().try_for_each_init(
        || {
            (
                BitPlaneDecodeContext::default(),
                BitPlaneDecodeBuffers::default(),
            )
        },
        |(bit_plane_ctx, buffers), task| -> Result<()> {
            for &idx in &code_blocks[task.code_blocks.clone()] {
                cancel.check()?;

                let code_block = &storage.code_blocks[idx];
                bitplane::decode(
                    code_block,
                    task.params.sub_band_type,
                    task.params.num_bitplanes,
                    code_block_style,
                    bit_plane_ctx,
                    buffers,
                    storage,
                    header.strict,
                )?;

                let x_offset = (code_block.rect.x0 - task.sub_band_x0) as usize;
                let y_offset = (code_block.rect.y0 - task.band_y0) as usize;
                let output = &mut task.band[y_offset * task.stride + x_offset..];

                dispatch!(level, simd => bit_plane_ctx.reconstruct(
                    simd,
                    output,
                    task.stride,
                    irreversible,
                    component_info.roi_shift,
                    task.params.dequantization_step,
                ));
            }

            Ok(())
        },
    )
}

#[derive(Clone, Copy)]
struct SubBandParams {
    sub_band_type: SubBandType,
    dequantization_step: f32,
    num_bitplanes: u8,
}

fn sub_band_params(
    sub_band: &SubBand,
    resolution: u8,
    component_info: &ComponentInfo,
) -> Result<SubBandParams> {
    let quantised =
        component_info.quantization_info.quantization_style != QuantizationStyle::NoQuantization;
    let dequantization_step = {
        if !quantised {
            1.0
        } else {
            let (exponent, mantissa) =
                component_info.exponent_mantissa(sub_band.sub_band_type, resolution)?;

            let r_b = {
                let log_gain = match sub_band.sub_band_type {
                    SubBandType::LowLow => 0,
                    SubBandType::LowHigh => 1,
                    SubBandType::HighLow => 1,
                    SubBandType::HighHigh => 2,
                };

                component_info.size_info.precision as u16 + log_gain
            };

            crate::math::pow2i(r_b as i32 - exponent as i32) * (1.0 + (mantissa as f32) / 2048.0)
        }
    };

    let num_bitplanes = {
        let (exponent, _) = component_info.exponent_mantissa(sub_band.sub_band_type, resolution)?;
        let num_bitplanes = (component_info.quantization_info.guard_bits as u16)
            .checked_add(exponent)
            .and_then(|x| x.checked_sub(1))
            .and_then(|x| x.checked_add(component_info.roi_shift as u16))
            .ok_or(DecodingError::InvalidBitplaneCount)?;

        if num_bitplanes > MAX_BITPLANE_COUNT as u16 {
            bail!(DecodingError::TooManyBitplanes);
        }

        num_bitplanes as u8
    };

    Ok(SubBandParams {
        sub_band_type: sub_band.sub_band_type,
        dequantization_step,
        num_bitplanes,
    })
}

#[cfg(not(feature = "threads"))]
fn decode_sub_band_bitplanes(
    sub_band_idx: usize,
    resolution: u8,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header,
    cancel: Cancel<'_>,
) -> Result<()> {
    let sub_band = &storage.sub_bands[sub_band_idx];
    let irreversible = component_info.wavelet_transform() == WaveletTransform::Irreversible97;
    let params = sub_band_params(sub_band, resolution, component_info)?;

    let level = Level::new();

    for precinct in sub_band
        .precincts
        .clone()
        .map(|idx| &storage.precincts[idx])
    {
        for code_block in precinct
            .code_blocks
            .clone()
            .map(|idx| &storage.code_blocks[idx])
        {
            cancel.check()?;

            // Coefficients start out zeroed, which is what an empty code block decodes to.
            if code_block.number_of_coding_passes == 0 {
                continue;
            }

            bitplane::decode(
                code_block,
                params.sub_band_type,
                params.num_bitplanes,
                &component_info.coding_style.parameters.code_block_style,
                &mut tile_ctx.bit_plane_decode_context,
                &mut tile_ctx.bit_plane_decode_buffers,
                storage,
                header.strict,
            )?;

            let x_offset = code_block.rect.x0 - sub_band.rect.x0;
            let y_offset = code_block.rect.y0 - sub_band.rect.y0;
            let sub_band_width = sub_band.rect.width() as usize;
            let base_idx = y_offset as usize * sub_band_width + x_offset as usize;
            let output = &mut storage.coefficients[sub_band.coefficients.clone()][base_idx..];

            dispatch!(level, simd => tile_ctx.bit_plane_decode_context.reconstruct(
                simd,
                output,
                sub_band_width,
                irreversible,
                component_info.roi_shift,
                params.dequantization_step,
            ));
        }
    }

    Ok(())
}

fn apply_level_shift(channel_data: &mut [ComponentData], cancel: Cancel<'_>) -> Result<()> {
    for channel in channel_data.iter_mut() {
        cancel.check()?;
        channel.level_shift_and_clamp();
    }

    Ok(())
}

fn store<'a>(
    tile: &'a Tile<'a>,
    header: &Header,
    tile_ctx: &mut TileDecodeContext,
    channel_data: &mut ComponentData,
    component_info: &ComponentInfo,
    cancel: Cancel<'_>,
) -> Result<()> {
    let idwt_output = &mut tile_ctx.idwt_output;
    let input = idwt_output.rect;

    if input.width() == 0 || input.height() == 0 {
        return Ok(());
    }

    let size_data = &header.size_data;
    let output = output_rect(tile, component_info, header);
    let (scale_x, scale_y) = size_data.output_scale(&component_info.size_info);

    if scale_x == 1
        && scale_y == 1
        && output.width() == size_data.image_width()
        && output.height() == size_data.image_height()
        && idwt_output.coefficients.len() == channel_data.container.truncated().len()
    {
        channel_data
            .container
            .swap_data(&mut idwt_output.coefficients);

        return Ok(());
    }

    let input_width = input.width() as usize;
    let image_width = size_data.image_width() as usize;
    let image_x_offset = size_data.image_x_offset();
    let image_y_offset = size_data.image_y_offset();

    let mut prev: Option<(u32, usize)> = None;

    for y in output.y0..output.y1 {
        cancel.check()?;

        let input_y = ((y + image_y_offset) / scale_y).max(input.y0) - input.y0;
        let row_start = y as usize * image_width + output.x0 as usize;
        let row_len = (output.x1 - output.x0) as usize;

        // Vertically subsampled components repeat the same output row
        // `scale_y` times, so copy the previous row instead of rebuilding it.
        if let Some((prev_input_y, prev_start)) = prev
            && prev_input_y == input_y
        {
            channel_data
                .container
                .copy_within(prev_start..prev_start + row_len, row_start);
            continue;
        }
        prev = Some((input_y, row_start));

        let input_row = &idwt_output.coefficients[input_y as usize * input_width..][..input_width];
        let output_row = &mut channel_data.container[row_start..][..row_len];

        if scale_x == 1 {
            output_row.copy_from_slice(input_row);
        } else {
            // Each input sample covers a run of `scale_x` output samples, so fill
            // whole runs instead of dividing per output sample.
            let mut x = output.x0;
            while x < output.x1 {
                let q = (x + image_x_offset) / scale_x;
                let input_x = q.max(input.x0) - input.x0;
                let next = ((q + 1) * scale_x - image_x_offset).clamp(x + 1, output.x1);
                output_row[(x - output.x0) as usize..(next - output.x0) as usize]
                    .fill(input_row[input_x as usize]);
                x = next;
            }
        }
    }

    Ok(())
}
