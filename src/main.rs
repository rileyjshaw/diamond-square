// Inspiration: https://www.youtube.com/watch?v=uuroYYLYA-w
use cairo::{Context, Format, ImageSurface};
use clap::{parser::ValueSource, value_parser, Arg, Command};
use palette::{convert::FromColorUnclamped, white_point::D65, FromColor, Lab, LabHue, Lch, Srgb};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::fs::File;
use std::time::Instant;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod gpu_renderer;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Quad {
    points: [[f64; 2]; 4],
    color: [f32; 3],
}

const MAX_DETAIL_LEVEL: u8 = 20;
const MAX_TILES_PER_SIDE: u64 = 1 << MAX_DETAIL_LEVEL;
const MAX_TILES_PER_GRID: u64 = MAX_TILES_PER_SIDE * MAX_TILES_PER_SIDE;

fn get_random_color(rng: &mut SmallRng) -> Lab<D65, f64> {
    let h: f64 = rng.random_range(0.0..=360.0); // Full hue range
    let l: f64 = rng.random_range(Lch::<D65, f64>::min_l()..=Lch::<D65, f64>::max_l());
    let c: f64 = rng.random_range(Lch::<D65, f64>::min_chroma()..=Lch::<D65, f64>::max_chroma());
    let lch = Lch::new(l, c, LabHue::from_degrees(h));
    Lab::from_color(lch)
}

fn round(x: f64, n: u32) -> f64 {
    let power_of_10 = 10.0_f64.powi(n as i32);
    (x * power_of_10).round() / power_of_10
}

fn quad_outside_image(points: [[f64; 2]; 4], size: u32) -> bool {
    // Keep crossing polygons even when every corner is outside. Include a
    // one-pixel margin for Cairo's default two-pixel stroke and antialiasing.
    (0..2).any(|axis| {
        points.iter().all(|p| p[axis] < -1.0)
            || points.iter().all(|p| p[axis] > f64::from(size) + 1.0)
    })
}

// Add a random position and color offset to a vertex.
fn introduce_entropy(
    rng: &mut SmallRng,
    vertex: (f64, f64, Option<Lab<D65, f64>>),
    max_position_offset_px: f64,
    position_offset_angle_range: Option<std::ops::Range<f64>>,
    max_color_offset_factor: ColorFactors,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    // The position offset is generated as polar coordinates. This removes the
    // square grid bias of random euclidean coordinates.
    let position_offset_angle_range = position_offset_angle_range.unwrap_or(0.0..2.0 * PI);
    let angle = rng.random_range(position_offset_angle_range);
    let magnitude = rng.random::<f64>() * max_position_offset_px;
    let x_offset = magnitude * angle.cos();
    let y_offset = magnitude * angle.sin();

    let lab_color = vertex.2.unwrap();
    let lch_color = Lch::<D65, f64>::from_color(lab_color);

    let min_l = Lch::<D65, f64>::min_l();
    let max_l = Lch::<D65, f64>::max_l();
    let min_c = Lch::<D65, f64>::min_chroma();
    let max_c = Lch::<D65, f64>::max_chroma();

    // Use bounded offsets for lightness and chroma.
    let new_l =
        calculate_bounded_offset(rng, min_l, max_l, lch_color.l, max_color_offset_factor.0[0]);
    let new_chroma = calculate_bounded_offset(
        rng,
        min_c,
        max_c,
        lch_color.chroma,
        max_color_offset_factor.0[1],
    );

    // Use simple offset for hue, since hue doesn’t have bounds.
    let h_offset =
        rng.random_range(-max_color_offset_factor.0[2]..=max_color_offset_factor.0[2]) * 180.0;
    let new_hue = (lch_color.hue.into_degrees() + h_offset) % 360.0;

    let x = vertex.0 + x_offset;
    let y = vertex.1 - y_offset; // Subtract y since the y-axis is flipped.
    let new_lch = Lch::new(new_l, new_chroma, LabHue::from_degrees(new_hue));
    let new_lab: Lab<D65, f64> = Lab::from_color(new_lch);

    (x, y, Some(new_lab))
}

fn with_color_override(
    vertex: (f64, f64, Option<Lab<D65, f64>>),
    color_slot: usize,
    color_overrides: &[Option<Lab<D65, f64>>],
) -> (f64, f64, Option<Lab<D65, f64>>) {
    color_overrides
        .get(color_slot)
        .copied()
        .flatten()
        .map_or(vertex, |color| (vertex.0, vertex.1, Some(color)))
}

fn color_slot_base_for_depth(depth: u8) -> usize {
    let previous_vertices_per_side = (1usize << depth) + 1;
    previous_vertices_per_side * previous_vertices_per_side
}

fn diamond_color_slot(
    diamond_slot_base: usize,
    pass_width: usize,
    x_idx: usize,
    y_idx: usize,
) -> usize {
    let even_rows_before = (y_idx + 1) / 2;
    let odd_rows_before = y_idx / 2;
    diamond_slot_base + even_rows_before * pass_width + odd_rows_before * (pass_width + 1) + x_idx
}

fn divide(
    vertex_positions: &mut Vec<(f64, f64, Option<Lab<D65, f64>>)>,
    config: &InitializedConfig,
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_step: f64,
    subsequent_position_offset_factor: f64,
    subsequent_color_offset_factor: ColorFactors,
    seed: u64,
    size: u32,
    mut max_position_offset_px: f64,
    mut max_color_offset_factor: ColorFactors,
    depth: u8,
) {
    if size < 2 {
        return;
    }

    let seed_offset = depth as u64 * MAX_TILES_PER_GRID;

    let half = size / 2;

    // Diminish the magnitude of the offsets as depth increases.
    if depth >= config.entropy_depth_position {
        max_position_offset_px *= subsequent_position_offset_factor;
    }
    if depth >= config.entropy_depth_color {
        for (value, decay) in max_color_offset_factor
            .0
            .iter_mut()
            .zip(subsequent_color_offset_factor.0)
        {
            *value *= decay;
        }
    }

    let n_square_iterations_xy = tiles_per_side / size;
    let pass_width = n_square_iterations_xy as usize;
    let depth_color_slot_base = color_slot_base_for_depth(depth);
    let diamond_slot_base = depth_color_slot_base + pass_width * pass_width;
    (0..n_square_iterations_xy)
        .into_par_iter()
        .flat_map(|y_idx| {
            let y = half + y_idx * size;
            (0..n_square_iterations_xy)
                .into_par_iter()
                .map(|x_idx| {
                    let x = half + x_idx * size;
                    let mut local_rng = SmallRng::seed_from_u64(
                        seed + seed_offset + x_idx as u64 + y_idx as u64 * MAX_TILES_PER_SIDE,
                    );

                    let vertex = square(
                        vertex_positions,
                        &mut local_rng,
                        tiles_per_side,
                        vertices_per_side,
                        px_per_step,
                        x as i32,
                        y as i32,
                        half as i32,
                        max_position_offset_px,
                        max_color_offset_factor,
                    );

                    let color_slot =
                        depth_color_slot_base + y_idx as usize * pass_width + x_idx as usize;

                    (
                        x,
                        y,
                        with_color_override(vertex, color_slot, &config.color_overrides),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(x, y, vertex)| {
            vertex_positions[get_vertex_index(x, y, vertices_per_side)] = vertex;
        });

    let n_diamond_iterations_y = tiles_per_side / half;
    (0..=n_diamond_iterations_y)
        .into_par_iter()
        .flat_map(|y_idx| {
            let y = y_idx * half;
            let x_start = (y + half) % size;
            let n_diamond_iterations_x = (tiles_per_side - x_start) / size;
            (0..=n_diamond_iterations_x)
                .into_par_iter()
                .map(|x_idx| {
                    let x = x_start + x_idx * size;
                    let mut local_rng = SmallRng::seed_from_u64(
                        seed + seed_offset + x_idx as u64 + y_idx as u64 * MAX_TILES_PER_SIDE,
                    );

                    let vertex = diamond(
                        vertex_positions,
                        &mut local_rng,
                        tiles_per_side,
                        vertices_per_side,
                        px_per_step,
                        x as i32,
                        y as i32,
                        half as i32,
                        max_position_offset_px,
                        max_color_offset_factor,
                    );

                    let color_slot = diamond_color_slot(
                        diamond_slot_base,
                        pass_width,
                        x_idx as usize,
                        y_idx as usize,
                    );

                    (
                        x,
                        y,
                        with_color_override(vertex, color_slot, &config.color_overrides),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(x, y, vertex)| {
            vertex_positions[get_vertex_index(x, y, vertices_per_side)] = vertex;
        });

    // Correct this level's boundary before finer interior points average it.
    if !config.allow_inside {
        constrain_grid_boundary(vertex_positions, tiles_per_side, config.px_per_side, half);
    }

    divide(
        vertex_positions,
        config,
        tiles_per_side,
        vertices_per_side,
        px_per_step,
        subsequent_position_offset_factor,
        subsequent_color_offset_factor,
        seed,
        half,
        max_position_offset_px,
        max_color_offset_factor,
        depth + 1,
    );
}

fn square(
    vertex_positions: &Vec<(f64, f64, Option<Lab<D65, f64>>)>,
    rng: &mut SmallRng,
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_step: f64,
    x: i32,
    y: i32,
    size: i32,
    max_position_offset_px: f64,
    max_color_offset_factor: ColorFactors,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    let neighbor_locations = [
        (x - size, y - size), // Upper left.
        (x + size, y - size), // Upper right.
        (x + size, y + size), // Lower right.
        (x - size, y + size), // Lower left.
    ];
    let neighbors = neighbor_locations.iter().map(|&(nx, ny)| {
        if nx < 0 || nx > tiles_per_side as i32 || ny < 0 || ny > tiles_per_side as i32 {
            (nx as f64 * px_per_step, ny as f64 * px_per_step, None)
        } else {
            vertex_positions[get_vertex_index(nx as u32, ny as u32, vertices_per_side)]
        }
    });

    let mut position_components_sum = [0.0, 0.0]; // X, Y
    let mut color_components_sum = [0.0, 0.0, 0.0]; // L, a, b
    let mut n_valid_colors = 0.0;
    for neighbor in neighbors {
        position_components_sum[0] += neighbor.0;
        position_components_sum[1] += neighbor.1;

        if let Some(color) = neighbor.2 {
            n_valid_colors += 1.0;
            color_components_sum[0] += color.l;
            color_components_sum[1] += color.a;
            color_components_sum[2] += color.b;
        }
    }
    // Divide positions by 4, since there are always 4 neighbors.
    let average_position = position_components_sum.map(|x| x / 4.0);
    let average_color_components = color_components_sum.map(|x| x / n_valid_colors);
    let average_color: Lab<D65, f64> = Lab::new(
        average_color_components[0],
        average_color_components[1],
        average_color_components[2],
    );

    introduce_entropy(
        rng,
        (
            average_position[0],
            average_position[1],
            Some(average_color),
        ),
        max_position_offset_px,
        None,
        max_color_offset_factor,
    )
}

fn diamond(
    vertex_positions: &Vec<(f64, f64, Option<Lab<D65, f64>>)>,
    rng: &mut SmallRng,
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_step: f64,
    x: i32,
    y: i32,
    size: i32,
    max_position_offset_px: f64,
    max_color_offset_factor: ColorFactors,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    let neighbor_locations = [
        (x, y - size), // Top.
        (x + size, y), // Right.
        (x, y + size), // Bottom.
        (x - size, y), // Left.
    ];
    let neighbors = neighbor_locations.iter().map(|&(nx, ny)| {
        if nx < 0 || nx > tiles_per_side as i32 || ny < 0 || ny > tiles_per_side as i32 {
            (nx as f64 * px_per_step, ny as f64 * px_per_step, None)
        } else {
            vertex_positions[get_vertex_index(nx as u32, ny as u32, vertices_per_side)]
        }
    });

    let mut position_components_sum = [0.0, 0.0]; // X, Y
    let mut color_components_sum = [0.0, 0.0, 0.0]; // L, a, b
    let mut n_valid_colors = 0.0;
    for neighbor in neighbors {
        position_components_sum[0] += neighbor.0;
        position_components_sum[1] += neighbor.1;

        if let Some(color) = neighbor.2 {
            n_valid_colors += 1.0;
            color_components_sum[0] += color.l;
            color_components_sum[1] += color.a;
            color_components_sum[2] += color.b;
        }
    }
    // Divide positions by 4, since there are always 4 neighbors.
    let average_position = position_components_sum.map(|x| x / 4.0);
    let average_color_components = color_components_sum.map(|x| x / n_valid_colors);
    let average_color: Lab<D65, f64> = Lab::new(
        average_color_components[0],
        average_color_components[1],
        average_color_components[2],
    );

    introduce_entropy(
        rng,
        (
            average_position[0],
            average_position[1],
            Some(average_color),
        ),
        max_position_offset_px,
        None,
        max_color_offset_factor,
    )
}

/// Lightness, chroma, hue; a scalar keeps the original filename format.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ColorFactors([f64; 3]);

impl ColorFactors {
    fn shared(value: f64) -> Self {
        Self([value; 3])
    }
}

impl std::fmt::Display for ColorFactors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [l, c, h] = self.0;
        if l == c && c == h {
            write!(f, "{l}")
        } else {
            write!(f, "{l}~{c}~{h}")
        }
    }
}

enum ColorFactorSpec {
    Shared(RangeOrSingleValue),
    Independent([RangeOrSingleValue; 3]),
}

impl ColorFactorSpec {
    fn sample(&self, rng: &mut SmallRng) -> ColorFactors {
        let mut sample = |value: &RangeOrSingleValue| match value {
            RangeOrSingleValue::SingleValue(value) => *value,
            RangeOrSingleValue::Range(start, end) => round(rng.random_range(*start..=*end), 3),
        };
        match self {
            Self::Shared(value) => ColorFactors::shared(sample(value)),
            Self::Independent(values) => ColorFactors(values.each_ref().map(sample)),
        }
    }
}

fn parse_color_factors(input: &str) -> Result<ColorFactorSpec, String> {
    let values = input
        .split(['/', '~'])
        .map(|part| {
            let value = parse_range_or_single_value(part.trim())?;
            let (start, end) = match &value {
                RangeOrSingleValue::SingleValue(v) => (*v, *v),
                RangeOrSingleValue::Range(a, b) => (*a, *b),
            };
            if !start.is_finite() || !end.is_finite() || start < 0.0 || end < start {
                return Err(
                    "Color offsets must be finite, nonnegative, with ordered ranges".to_string(),
                );
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>, String>>()?;
    match values.len() {
        1 => Ok(ColorFactorSpec::Shared(values.into_iter().next().unwrap())),
        3 => Ok(ColorFactorSpec::Independent(
            values.try_into().ok().unwrap(),
        )),
        _ => Err("Expected a shared color offset or lightness/chroma/hue".to_string()),
    }
}

// Helper enum to handle two types of return values.
enum RangeOrSingleValue {
    SingleValue(f64),
    Range(f64, f64),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RenderBackend {
    Auto,
    Cpu,
    Gpu,
}

impl RenderBackend {
    fn parse(input: &str) -> Result<Self, String> {
        match input {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => Err("renderer must be one of: auto, cpu, gpu".to_string()),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
        }
    }
}

fn parse_range_or_single_value(input: &str) -> Result<RangeOrSingleValue, String> {
    // Check if the input is a range (formatted as "[x, y]")
    if input.starts_with('[') && input.ends_with(']') {
        // Remove brackets and split by comma
        let parts: Vec<&str> = input[1..input.len() - 1].split(',').collect();
        if parts.len() != 2 {
            return Err("Range must have two values".to_string());
        }

        // Parse the numbers.
        let start = parts[0]
            .trim()
            .parse::<f64>()
            .map_err(|_| "Invalid start value in range".to_string())?;
        let end = parts[1]
            .trim()
            .parse::<f64>()
            .map_err(|_| "Invalid end value in range".to_string())?;

        Ok(RangeOrSingleValue::Range(start, end))
    } else {
        // Try to parse as a single f64 value.
        let value = input
            .parse::<f64>()
            .map_err(|_| "Invalid single value".to_string())?;
        Ok(RangeOrSingleValue::SingleValue(value))
    }
}

fn normalize_hex_color(input: &str) -> Option<String> {
    let token = input.trim();
    let hex = token.strip_prefix('#').unwrap_or(token);
    if !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }

    match hex.len() {
        3 => Some(
            hex.chars()
                .flat_map(|c| [c, c])
                .collect::<String>()
                .to_lowercase(),
        ),
        6 => Some(hex.to_lowercase()),
        _ => None,
    }
}

fn parse_hex_color(input: &str) -> Option<Lab<D65, f64>> {
    let hex = normalize_hex_color(input)?;
    let value = u32::from_str_radix(&hex, 16).ok()?;
    let rgb = Srgb::new(
        ((value >> 16) & 0xff) as u8,
        ((value >> 8) & 0xff) as u8,
        (value & 0xff) as u8,
    )
    .into_format::<f64>()
    .into_linear();

    Some(Lab::from_color(rgb))
}

fn parse_color_overrides(input: &str) -> Vec<Option<Lab<D65, f64>>> {
    input.split(',').map(parse_hex_color).collect()
}

fn serialize_color_overrides(input: &str) -> String {
    input
        .split(',')
        .map(|token| normalize_hex_color(token).unwrap_or_else(|| "x".to_string()))
        .collect::<Vec<_>>()
        .join(",")
}

fn populate_config_from_recreate_arg(config: &mut Config, config_string: &str) {
    // Clean up useless parts of the filename if present.
    let config_string = config_string
        .strip_prefix("output_")
        .unwrap_or(config_string);
    let config_string = config_string.strip_suffix(".png").unwrap_or(config_string);
    let config_string = config_string.strip_suffix(".jpg").unwrap_or(config_string);

    let parts: Vec<&str> = config_string.split('_').collect();
    let is_legacy_format = parts.len() == 8;
    if !is_legacy_format && !(10..=13).contains(&parts.len()) {
        panic!("Incorrect format for 'recreate' argument");
    }

    // Filenames without an allow-inside bit predate boundary constraints.
    config.allow_inside = true;

    // Parse the parts. Add error handling for robustness.
    config.seed = Some(parts[0].parse::<u64>().expect("Invalid seed format"));
    config.px_per_side = Some(parts[1].parse::<u32>().expect("Invalid px format"));
    config.detail_level = Some(
        parts[2]
            .parse::<u8>()
            .expect("Invalid detail format")
            .min(MAX_DETAIL_LEVEL),
    );
    config.initial_position_offset_factor = Some(parse_range_or_single_value(parts[3]));
    config.subsequent_position_offset_factor = Some(parse_range_or_single_value(parts[4]));
    config.initial_color_offset_factor = Some(parse_color_factors(parts[5]));
    config.subsequent_color_offset_factor = Some(parse_color_factors(parts[6]));
    config.should_show_gaps = Some(parts[7].parse::<u8>().expect("Invalid gaps format") > 0);
    if is_legacy_format {
        config.entropy_depth_position = Some(0);
        config.entropy_depth_color = Some(1);
    } else {
        config.entropy_depth_position = Some(
            parts[8]
                .parse::<u8>()
                .expect("Invalid entropy depth (position) format"),
        );
        config.entropy_depth_color = Some(
            parts[9]
                .parse::<u8>()
                .expect("Invalid entropy depth (color) format"),
        );
        // Boolean bits precede optional colors. Serialized color lists never
        // consist of a single 0 or 1, so older filenames remain unambiguous.
        let has_smooth_flag =
            parts.len() >= 12 || (parts.len() == 11 && matches!(parts[10], "0" | "1"));
        let mut color_index = if has_smooth_flag {
            config.smooth = match parts[10] {
                "0" => false,
                "1" => true,
                _ => panic!("Invalid smooth flag: expected 0 or 1"),
            };
            11
        } else {
            10
        };
        if has_smooth_flag
            && (parts.len() == 13 || parts.get(11).is_some_and(|part| matches!(*part, "0" | "1")))
        {
            config.allow_inside = match parts[11] {
                "0" => false,
                "1" => true,
                _ => panic!("Invalid allow-inside flag: expected 0 or 1"),
            };
            color_index = 12;
        }
        if let Some(colors) = parts.get(color_index) {
            config.color_overrides = Some((*colors).to_string());
        }
    };
}

#[derive(Default)]
struct Config {
    seed: Option<u64>,
    px_per_side: Option<u32>,
    detail_level: Option<u8>,
    initial_position_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    subsequent_position_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    initial_color_offset_factor: Option<Result<ColorFactorSpec, String>>,
    subsequent_color_offset_factor: Option<Result<ColorFactorSpec, String>>,
    should_show_gaps: Option<bool>,
    entropy_depth_position: Option<u8>,
    entropy_depth_color: Option<u8>,
    render_backend: Option<RenderBackend>,
    color_overrides: Option<String>,
    smooth: bool,
    allow_inside: bool,
}

struct InitializedConfig {
    seed: Option<u64>,
    px_per_side: u32,
    detail_level: u8,
    initial_position_offset_factor: Result<RangeOrSingleValue, String>,
    subsequent_position_offset_factor: Result<RangeOrSingleValue, String>,
    initial_color_offset_factor: Result<ColorFactorSpec, String>,
    subsequent_color_offset_factor: Result<ColorFactorSpec, String>,
    should_show_gaps: bool,
    entropy_depth_position: u8,
    entropy_depth_color: u8,
    render_backend: RenderBackend,
    color_overrides: Vec<Option<Lab<D65, f64>>>,
    color_overrides_config: Option<String>,
    smooth: bool,
    allow_inside: bool,
}

impl Config {
    fn initialize(self) -> Result<InitializedConfig, &'static str> {
        if self.smooth
            && (self.render_backend == Some(RenderBackend::Cpu)
                || self.should_show_gaps == Some(true))
        {
            return Err("--smooth requires GPU rendering without --gaps");
        }
        let color_overrides = self
            .color_overrides
            .as_deref()
            .map(parse_color_overrides)
            .unwrap_or_default();
        let color_overrides_config = self
            .color_overrides
            .as_deref()
            .map(serialize_color_overrides);

        Ok(InitializedConfig {
            seed: self.seed,
            px_per_side: self.px_per_side.ok_or("px_per_side is missing")?,
            detail_level: self.detail_level.ok_or("detail_level is missing")?,
            initial_position_offset_factor: self
                .initial_position_offset_factor
                .ok_or("initial_position_offset_factor is missing")?,
            subsequent_position_offset_factor: self
                .subsequent_position_offset_factor
                .ok_or("subsequent_position_offset_factor is missing")?,
            initial_color_offset_factor: self
                .initial_color_offset_factor
                .ok_or("initial_color_offset_factor is missing")?,
            subsequent_color_offset_factor: self
                .subsequent_color_offset_factor
                .ok_or("subsequent_color_offset_factor is missing")?,
            should_show_gaps: self.should_show_gaps.ok_or("show_gaps is missing")?,
            entropy_depth_position: self
                .entropy_depth_position
                .ok_or("entropy_depth_position is missing")?,
            entropy_depth_color: self
                .entropy_depth_color
                .ok_or("entropy_depth_color is missing")?,
            render_backend: self.render_backend.unwrap_or(RenderBackend::Auto),
            color_overrides,
            color_overrides_config,
            smooth: self.smooth,
            allow_inside: self.allow_inside,
        })
    }
}

fn main() {
    let matches = Command::new("Diamond-square image generator")
        .version("1.0")
        .author("Riley J. Shaw <i@rileyjshaw.com>")
        .about("Makes fractals.")
        .arg(Arg::new("pixels per side")
            .short('p')
            .long("px")
            .help("Output resolution in pixels")
            .default_value("1000")
            .value_parser(value_parser!(u32).range(100..)))
        .arg(Arg::new("detail level")
            .short('d')
            .long("detail")
            .help("Level of detail, calculated as 2^x subdivisions")
            .default_value("10")
            .value_parser(value_parser!(u8)))
        .arg(Arg::new("initial position offset factor")
            .short('w')
            .long("initial-position-offset")
            .alias("p0")
            .help("A percentage or range:\n\tLow:  square canvas.\n\tHigh: twisted fabric.\n")
            .default_value("[0.3,0.8]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("subsequent position offset factor")
            .short('x')
            .long("subsequent-position-offset")
            .alias("pn")
            .help("A percentage or range:\n\tLow: flat, “2d”, gradient.\n\tHigh: chaotic, “3d”, landscape.\n")
            .default_value("[0.35,0.7]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("initial color offset factor")
            .short('y')
            .long("initial-color-offset")
            .aliases(&["c0", "initial-colour-offset"])
            .help("A shared percentage/range, or L/C/H (e.g. 0.1/0.5/0.2):\n\tLow: colors defined by the corners.\n\tHigh: distinct inner colors.\n")
            .default_value("[0.3,1.0]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("subsequent color offset factor")
            .short('z')
            .long("subsequent-color-offset")
            .aliases(&["cn", "subsequent-colour-offset"])
            .help("A shared percentage/range, or L/C/H (e.g. 0.5/0.7/0.9):\n\tLow: unbroken stretches of uniform color.\n\tHigh: more color variation.\n")
            .default_value("[0.25,0.8]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("show gaps")
            .short('g')
            .long("gaps")
            .help("Show gaps between tiles.\n\tWith gaps: light, dreamy.\n\tWithout gaps: dark, vibrant.")
            .action(clap::ArgAction::SetTrue))
        .arg(Arg::new("smooth")
            .long("smooth")
            .help("Interpolate all four corner colors across each quad's triangles (GPU only).")
            .conflicts_with("use cpu")
            .conflicts_with("show gaps")
            .action(clap::ArgAction::SetTrue))
        .arg(Arg::new("seed")
            .short('s')
            .long("seed")
            .help("Static seed for the RNG.")
            .value_parser(value_parser!(u64)))
        .arg(Arg::new("loop")
            .short('l')
            .long("loop")
            .help("Generate multiple images. Specify the number of iterations, or 0 to loop indefinitely.")
            .value_parser(value_parser!(u32)))
        .arg(Arg::new("recreate")
            .short('r')
            .long("recreate")
            .help("Recreate an image using a previously generated filename.")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("entropy depth (position)")
            .short('a')
            .long("entropy-depth-position")
            .visible_alias("edp")
            .help("The depth at which initial position offset factors start to diminish.")
            .default_value("0")
            .value_parser(value_parser!(u8)))
        .arg(Arg::new("entropy depth (color)")
            .short('b')
            .long("entropy-depth-color")
            .visible_alias("edc")
            .alias("entropy-depth-colour")
            .help("The depth at which initial color offset factors start to diminish.")
            .default_value("1")
            .value_parser(value_parser!(u8)))
        .arg(Arg::new("allow-inside")
            .long("allow-inside")
            .help("Allow grid edges to move inside the image frame (original behavior).")
            .action(clap::ArgAction::SetTrue))
        .arg(Arg::new("open image")
            .short('o')
            .long("open")
            .help("Show images in Preview after creation.")
            .action(clap::ArgAction::SetTrue))
        .arg(Arg::new("renderer")
            .long("renderer")
            .help("Rendering backend to use: auto, cpu, or gpu. Auto uses Cairo for gap rendering, and GPU otherwise with CPU fallback.")
            .default_value("auto")
            .value_parser(["auto", "cpu", "gpu"]))
        .arg(Arg::new("colors")
            .short('c')
            .long("colors")
            .aliases(&["colours", "initial-colors", "initial-colours"])
            .help("Comma-separated hex colours for deterministic slots: 4 corners, then square/diamond passes. Invalid entries fall back to generated colours.")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("use cpu")
            .long("cpu")
            .help("Alias for --renderer=cpu.")
            .conflicts_with("use gpu")
            .conflicts_with("renderer")
            .action(clap::ArgAction::SetTrue))
        .arg(Arg::new("use gpu")
            .long("gpu")
            .help("Alias for --renderer=gpu. The GPU renderer does not reproduce Cairo’s antialiased gap effect.")
            .conflicts_with("use cpu")
            .conflicts_with("renderer")
            .action(clap::ArgAction::SetTrue))
        .get_matches();

    let mut config = Config {
        seed: None,
        px_per_side: None,
        detail_level: None,
        initial_position_offset_factor: None,
        subsequent_position_offset_factor: None,
        initial_color_offset_factor: None,
        subsequent_color_offset_factor: None,
        should_show_gaps: None,
        entropy_depth_position: None,
        entropy_depth_color: None,
        render_backend: None,
        color_overrides: None,
        smooth: false,
        allow_inside: false,
    };

    if let Some(recreate_arg) = matches.get_one::<String>("recreate") {
        populate_config_from_recreate_arg(&mut config, recreate_arg);
    }

    config.smooth |= matches.get_flag("smooth");
    config.allow_inside |= matches.get_flag("allow-inside");

    if config.seed.is_none()
        || matches
            .value_source("seed")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.seed = matches.get_one::<u64>("seed").copied();
    }

    if config.px_per_side.is_none()
        || matches
            .value_source("pixels per side")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.px_per_side = matches.get_one::<u32>("pixels per side").copied();
    }

    if config.detail_level.is_none()
        || matches
            .value_source("detail level")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.detail_level = Some(
            matches
                .get_one::<u8>("detail level")
                .copied()
                .unwrap()
                .min(MAX_DETAIL_LEVEL),
        );
    }

    if config.initial_position_offset_factor.is_none()
        || matches
            .value_source("initial position offset factor")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.initial_position_offset_factor = Some(parse_range_or_single_value(
            matches
                .get_one::<String>("initial position offset factor")
                .unwrap(),
        ));
    }

    if config.subsequent_position_offset_factor.is_none()
        || matches
            .value_source("subsequent position offset factor")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.subsequent_position_offset_factor = Some(parse_range_or_single_value(
            matches
                .get_one::<String>("subsequent position offset factor")
                .unwrap(),
        ));
    }

    if config.initial_color_offset_factor.is_none()
        || matches
            .value_source("initial color offset factor")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.initial_color_offset_factor = Some(parse_color_factors(
            matches
                .get_one::<String>("initial color offset factor")
                .unwrap(),
        ));
    }

    if config.subsequent_color_offset_factor.is_none()
        || matches
            .value_source("subsequent color offset factor")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.subsequent_color_offset_factor = Some(parse_color_factors(
            matches
                .get_one::<String>("subsequent color offset factor")
                .unwrap(),
        ));
    }

    if config.should_show_gaps.is_none()
        || matches
            .value_source("show gaps")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.should_show_gaps = Some(matches.get_flag("show gaps"));
    }

    if config.entropy_depth_position.is_none()
        || matches
            .value_source("entropy depth (position)")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.entropy_depth_position = matches.get_one::<u8>("entropy depth (position)").copied();
    }

    if config.entropy_depth_color.is_none()
        || matches
            .value_source("entropy depth (color)")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.entropy_depth_color = matches.get_one::<u8>("entropy depth (color)").copied();
    }

    if config.render_backend.is_none() {
        config.render_backend = Some(if matches.get_flag("use cpu") {
            RenderBackend::Cpu
        } else if matches.get_flag("use gpu") {
            RenderBackend::Gpu
        } else {
            RenderBackend::parse(matches.get_one::<String>("renderer").unwrap()).unwrap()
        });
    }

    if config.color_overrides.is_none()
        || matches
            .value_source("colors")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.color_overrides = matches.get_one::<String>("colors").cloned();
    }

    let n_iterations = matches.get_one::<u32>("loop").map_or_else(
        || 1,                                                            // Default if --loop is unset
        |&loop_value| if loop_value > 0 { loop_value } else { 1 << 31 }, // Transform "0" to 2^31
    );

    let should_open_image = matches.get_flag("open image");

    match config.initialize() {
        Ok(initialized_config) => {
            println!("Configuration loaded. Please wait while I get creative!");
            for i in 0..n_iterations {
                println!("\nDreaming up image {} of {}…", i + 1, n_iterations);
                draw(&initialized_config, should_open_image);
            }
        }
        Err(e) => {
            // Handle the error (e.g., log the error, notify the user)
            eprintln!("Failed to initialize config: {}", e);
        }
    }
}

fn get_vertex_index(x: u32, y: u32, vertices_per_side: u32) -> usize {
    (x + y * vertices_per_side) as usize
}

fn constrain_grid_boundary(
    vertices: &mut [(f64, f64, Option<Lab<D65, f64>>)],
    tiles_per_side: u32,
    image_size: u32,
    spacing: u32,
) {
    let stride = tiles_per_side + 1;
    let frame = f64::from(image_size);
    // Only constrain the axis normal to each edge. Corners receive both
    // constraints; outward displacement and interior vertices are preserved.
    for i in (0..=tiles_per_side).step_by(spacing as usize) {
        let left = &mut vertices[get_vertex_index(0, i, stride)];
        left.0 = left.0.min(0.0);
        let right = &mut vertices[get_vertex_index(tiles_per_side, i, stride)];
        right.0 = right.0.max(frame);
        let top = &mut vertices[get_vertex_index(i, 0, stride)];
        top.1 = top.1.min(0.0);
        let bottom = &mut vertices[get_vertex_index(i, tiles_per_side, stride)];
        bottom.1 = bottom.1.max(frame);
    }
}

fn draw(config: &InitializedConfig, should_open_image: bool) {
    // Start the timer.
    let program_timer = Instant::now();
    let mut section_timer = Instant::now();

    // Halloween, also when I got my appendix removed.
    let oct_31_2023: SystemTime = UNIX_EPOCH + Duration::from_secs(1698710400);

    let seed = config.seed.unwrap_or_else(|| {
        // Use the current system time as a seed if None.
        SystemTime::now()
            .duration_since(oct_31_2023)
            .expect("Time went backwards.")
            .as_millis() as u64
    });

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut unseeded_rng: SmallRng = rand::make_rng();

    let initial_position_offset_factor = match config.initial_position_offset_factor.as_ref() {
        Ok(RangeOrSingleValue::SingleValue(value)) => *value,
        Ok(RangeOrSingleValue::Range(start, end)) => {
            round(unseeded_rng.random_range(*start..=*end), 3)
        }
        Err(err) => panic!("{}", err),
    };
    let subsequent_position_offset_factor = match config.subsequent_position_offset_factor.as_ref()
    {
        Ok(RangeOrSingleValue::SingleValue(value)) => *value,
        Ok(RangeOrSingleValue::Range(start, end)) => {
            round(unseeded_rng.random_range(*start..=*end), 3)
        }
        Err(err) => panic!("{}", err),
    };
    let initial_color_offset_factor = config
        .initial_color_offset_factor
        .as_ref()
        .unwrap_or_else(|err| panic!("{err}"))
        .sample(&mut unseeded_rng);
    let subsequent_color_offset_factor = config
        .subsequent_color_offset_factor
        .as_ref()
        .unwrap_or_else(|err| panic!("{err}"))
        .sample(&mut unseeded_rng);

    // Derived constants:
    let tiles_per_side: u32 = 1 << config.detail_level; // Must be a power of 2.
    let vertices_per_side: u32 = tiles_per_side + 1;
    let px_per_step: f64 = config.px_per_side as f64 / tiles_per_side as f64;
    let initial_position_offset_px: f64 =
        config.px_per_side as f64 * initial_position_offset_factor;
    let requested_backend = config.render_backend;
    let mut render_backend = select_render_backend(requested_backend, config.should_show_gaps);

    println!(
        "Using {} rendering{}.",
        render_backend.label(),
        if requested_backend == RenderBackend::Auto {
            " (auto)"
        } else {
            ""
        }
    );
    if render_backend == RenderBackend::Gpu && config.should_show_gaps {
        println!(
            "Note: GPU rendering does not reproduce Cairo’s antialiased gap effect. Use --cpu for exact gap rendering."
        );
    }

    let mut vertex_positions: Vec<(f64, f64, Option<Lab<D65, f64>>)> =
        vec![(0.0, 0.0, None); (vertices_per_side as u64 * vertices_per_side as u64) as usize];

    println!(
        "Initialization complete (Δ {:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );
    section_timer = Instant::now();

    // Initialize the vertex positions and colors for each corner.
    let c1 = get_random_color(&mut rng);
    let c2 = get_random_color(&mut rng);
    let c3 = get_random_color(&mut rng);
    let c4 = get_random_color(&mut rng);
    vertex_positions[get_vertex_index(0, 0, vertices_per_side)] = with_color_override(
        introduce_entropy(
            &mut rng,
            (0.0, 0.0, Some(c1)),
            initial_position_offset_px,
            Some(PI / 2.0..PI),
            ColorFactors::shared(0.0),
        ),
        0,
        &config.color_overrides,
    );
    vertex_positions[get_vertex_index(tiles_per_side, 0, vertices_per_side)] = with_color_override(
        introduce_entropy(
            &mut rng,
            (config.px_per_side as f64, 0.0, Some(c2)),
            initial_position_offset_px,
            Some(0.0..PI / 2.0),
            ColorFactors::shared(0.0),
        ),
        1,
        &config.color_overrides,
    );
    vertex_positions[get_vertex_index(tiles_per_side, tiles_per_side, vertices_per_side)] =
        with_color_override(
            introduce_entropy(
                &mut rng,
                (
                    config.px_per_side as f64,
                    config.px_per_side as f64,
                    Some(c3),
                ),
                initial_position_offset_px,
                Some(3.0 * PI / 2.0..2.0 * PI),
                ColorFactors::shared(0.0),
            ),
            2,
            &config.color_overrides,
        );
    vertex_positions[get_vertex_index(0, tiles_per_side, vertices_per_side)] = with_color_override(
        introduce_entropy(
            &mut rng,
            (0.0, config.px_per_side as f64, Some(c4)),
            initial_position_offset_px,
            Some(PI..3.0 * PI / 2.0),
            ColorFactors::shared(0.0),
        ),
        3,
        &config.color_overrides,
    );

    if !config.allow_inside {
        constrain_grid_boundary(
            &mut vertex_positions,
            tiles_per_side,
            config.px_per_side,
            tiles_per_side,
        );
    }

    // Calculate the rest of the vertex positions using the diamond-square algorithm.
    divide(
        &mut vertex_positions,
        config,
        tiles_per_side,
        vertices_per_side,
        px_per_step,
        subsequent_position_offset_factor,
        subsequent_color_offset_factor,
        seed,
        tiles_per_side,
        initial_position_offset_px,
        initial_color_offset_factor,
        0,
    );

    println!(
        "Position calculation complete (Δ {:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );
    section_timer = Instant::now();

    // Save the image with the seed and config values in the filename.
    let mut settings_string = format!(
        "{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}",
        config.px_per_side,
        config.detail_level,
        initial_position_offset_factor,
        subsequent_position_offset_factor,
        initial_color_offset_factor,
        subsequent_color_offset_factor,
        config.should_show_gaps as u8,
        config.entropy_depth_position,
        config.entropy_depth_color,
        config.smooth as u8,
        config.allow_inside as u8,
    );
    if let Some(color_overrides_config) = &config.color_overrides_config {
        settings_string.push('_');
        settings_string.push_str(color_overrides_config);
    }
    let filename = format!("output_{}_{}.png", seed, settings_string);

    let render_result = if render_backend == RenderBackend::Gpu {
        match render_gpu_to_png(
            config,
            tiles_per_side,
            vertices_per_side,
            &vertex_positions,
            &filename,
        ) {
            Ok(()) => Ok(()),
            Err(err) if requested_backend == RenderBackend::Auto && !config.smooth => {
                eprintln!("GPU rendering failed ({err}); falling back to CPU.");
                render_backend = RenderBackend::Cpu;
                render_cpu_to_png(
                    config,
                    tiles_per_side,
                    vertices_per_side,
                    &vertex_positions,
                    &filename,
                )
            }
            Err(err) => Err(err),
        }
    } else {
        render_cpu_to_png(
            config,
            tiles_per_side,
            vertices_per_side,
            &vertex_positions,
            &filename,
        )
    };

    match render_result {
        Ok(()) => {
            println!(
                "{} rendering complete (Δ {:.2} sec)",
                render_backend.label(),
                section_timer.elapsed().as_secs_f64()
            );
            println!("File saved to {}", filename);
        }
        Err(err) => {
            eprintln!("Error rendering image: {}", err);
            return;
        }
    }

    println!(
        "Image generation complete (Σ {:.2} sec).",
        program_timer.elapsed().as_secs_f64()
    );

    // Open the image in Preview.
    if should_open_image {
        if let Err(e) = std::process::Command::new("open").arg(&filename).status() {
            eprintln!("Failed to open the file: {}", e);
        }
    }
}

fn select_render_backend(
    requested_backend: RenderBackend,
    should_show_gaps: bool,
) -> RenderBackend {
    match requested_backend {
        RenderBackend::Auto if should_show_gaps => RenderBackend::Cpu,
        RenderBackend::Auto => RenderBackend::Gpu,
        backend => backend,
    }
}

fn lab_to_srgb(color: Lab<D65, f64>) -> [f32; 3] {
    let in_gamut = |rgb: Srgb<f64>| {
        [rgb.red, rgb.green, rgb.blue]
            .iter()
            .all(|channel| (0.0..=1.0).contains(channel))
    };
    let mut rgb_color = Srgb::<f64>::from_color_unclamped(color);
    if !in_gamut(rgb_color) {
        // Search along constant Lab lightness and LCh hue toward neutral.
        // Unclamped conversion is essential: clipping would hide gamut exits.
        let lch = Lch::from_color(color);
        let lightness = lch.l.clamp(0.0, 100.0);
        let mut low = 0.0;
        let mut high = lch.chroma;
        rgb_color = Srgb::from_color_unclamped(Lch::new(lightness, 0.0, lch.hue));
        for _ in 0..24 {
            let chroma = (low + high) / 2.0;
            let candidate = Srgb::from_color_unclamped(Lch::new(lightness, chroma, lch.hue));
            if in_gamut(candidate) {
                low = chroma;
                rgb_color = candidate;
            } else {
                high = chroma;
            }
        }
    }

    [
        rgb_color.red.clamp(0.0, 1.0) as f32,
        rgb_color.green.clamp(0.0, 1.0) as f32,
        rgb_color.blue.clamp(0.0, 1.0) as f32,
    ]
}

fn visible_quad(
    vertex_positions: &[(f64, f64, Option<Lab<D65, f64>>)],
    x: u32,
    y: u32,
    vertices_per_side: u32,
    px_per_side: u32,
) -> Option<Quad> {
    let p1 = vertex_positions[get_vertex_index(x, y, vertices_per_side)];
    let p2 = vertex_positions[get_vertex_index(x + 1, y, vertices_per_side)];
    let p3 = vertex_positions[get_vertex_index(x + 1, y + 1, vertices_per_side)];
    let p4 = vertex_positions[get_vertex_index(x, y + 1, vertices_per_side)];

    let points = [[p1.0, p1.1], [p2.0, p2.1], [p3.0, p3.1], [p4.0, p4.1]];
    if quad_outside_image(points, px_per_side) {
        return None;
    }

    let Some(color) = p1.2 else {
        return None;
    };

    Some(Quad {
        points,
        color: lab_to_srgb(color),
    })
}

fn prepare_quad_chunk(
    vertex_positions: &[(f64, f64, Option<Lab<D65, f64>>)],
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_side: u32,
    indices: std::ops::Range<usize>,
) -> Vec<Quad> {
    indices
        .into_par_iter()
        .filter_map(|index| {
            visible_quad(
                vertex_positions,
                (index % tiles_per_side as usize) as u32,
                (index / tiles_per_side as usize) as u32,
                vertices_per_side,
                px_per_side,
            )
        })
        .collect()
}

fn try_for_each_visible_quad<F, E>(
    vertex_positions: &[(f64, f64, Option<Lab<D65, f64>>)],
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_side: u32,
    mut f: F,
) -> Result<(), E>
where
    F: FnMut(Quad) -> Result<(), E>,
{
    // Keep Cairo on this thread, while parallelizing color conversion in bounded batches.
    const CPU_CHUNK_SIZE: usize = 16_384;
    let total = tiles_per_side as usize * tiles_per_side as usize;
    for start in (0..total).step_by(CPU_CHUNK_SIZE) {
        for quad in prepare_quad_chunk(
            vertex_positions,
            tiles_per_side,
            vertices_per_side,
            px_per_side,
            start..(start + CPU_CHUNK_SIZE).min(total),
        ) {
            f(quad)?;
        }
    }

    Ok(())
}

fn render_cpu_to_png(
    config: &InitializedConfig,
    tiles_per_side: u32,
    vertices_per_side: u32,
    vertex_positions: &[(f64, f64, Option<Lab<D65, f64>>)],
    filename: &str,
) -> Result<(), String> {
    let surface = ImageSurface::create(
        Format::ARgb32,
        config.px_per_side as i32,
        config.px_per_side as i32,
    )
    .map_err(|err| format!("failed to create Cairo surface: {err}"))?;
    let cr =
        Context::new(&surface).map_err(|err| format!("failed to create Cairo context: {err}"))?;

    cr.set_source_rgb(1.0, 1.0, 1.0);
    cr.paint()
        .map_err(|err| format!("failed to paint background: {err}"))?;

    try_for_each_visible_quad(
        vertex_positions,
        tiles_per_side,
        vertices_per_side,
        config.px_per_side,
        |quad| -> Result<(), cairo::Error> {
            let [p1, p2, p3, p4] = quad.points;

            cr.move_to(p1[0], p1[1]);
            cr.line_to(p2[0], p2[1]);
            cr.line_to(p3[0], p3[1]);
            cr.line_to(p4[0], p4[1]);
            cr.close_path();
            cr.set_source_rgb(
                quad.color[0].into(),
                quad.color[1].into(),
                quad.color[2].into(),
            );

            if config.should_show_gaps {
                cr.fill()?;
            } else {
                cr.fill_preserve()?;
                cr.stroke()?;
            }

            Ok(())
        },
    )
    .map_err(|err| format!("failed to draw CPU quad: {err}"))?;

    surface.flush();

    let mut file = File::create(filename).map_err(|err| format!("failed to create PNG: {err}"))?;
    surface
        .write_to_png(&mut file)
        .map_err(|err| format!("failed to write PNG: {err}"))
}

fn render_gpu_to_png(
    config: &InitializedConfig,
    tiles_per_side: u32,
    vertices_per_side: u32,
    vertex_positions: &[(f64, f64, Option<Lab<D65, f64>>)],
    filename: &str,
) -> Result<(), String> {
    let gpu_renderer =
        pollster::block_on(gpu_renderer::GpuRenderer::with_smoothing(config.smooth))?;
    let total = tiles_per_side as usize * tiles_per_side as usize;
    let chunk_size = gpu_renderer.quads_per_chunk();
    // Reverse chunk order plus reverse order within each upload preserves the
    // renderer's front-to-back traversal of the original painter order.
    let chunks = (0..total.div_ceil(chunk_size)).rev().map(|chunk| {
        let start = chunk * chunk_size;
        let indices = start..(start + chunk_size).min(total);
        if config.smooth {
            let (quads, corner_colors) = indices
                .into_par_iter()
                .filter_map(|index| {
                    let x = (index % tiles_per_side as usize) as u32;
                    let y = (index / tiles_per_side as usize) as u32;
                    let quad = visible_quad(
                        vertex_positions,
                        x,
                        y,
                        vertices_per_side,
                        config.px_per_side,
                    )?;
                    let colors = [(x + 1, y), (x + 1, y + 1), (x, y + 1)].map(|(x, y)| {
                        lab_to_srgb(
                            vertex_positions[get_vertex_index(x, y, vertices_per_side)]
                                .2
                                .unwrap(),
                        )
                    });
                    Some((quad, colors))
                })
                .unzip();
            gpu_renderer::QuadChunk {
                quads,
                corner_colors,
            }
        } else {
            gpu_renderer::QuadChunk {
                quads: prepare_quad_chunk(
                    vertex_positions,
                    tiles_per_side,
                    vertices_per_side,
                    config.px_per_side,
                    indices,
                ),
                corner_colors: Vec::new(),
            }
        }
    });
    let image = gpu_renderer.render_chunks(chunks, config.px_per_side, config.px_per_side)?;
    image
        .save(filename)
        .map_err(|err| format!("failed to save GPU PNG: {err}"))
}

// Add a random offset while preserving the full endpoint-to-endpoint possibility
// space. The sample range is clipped before drawing so large offsets don't pile
// up on black, white, or chroma extremes.
fn calculate_bounded_offset(
    rng: &mut SmallRng,
    min_value: f64,
    max_value: f64,
    current_value: f64,
    max_offset_factor: f64,
) -> f64 {
    let range = max_value - min_value;
    let max_offset = max_offset_factor * range;
    let min_offset = (min_value - current_value).max(-max_offset);
    let max_offset = (max_value - current_value).min(max_offset);
    let random_offset = rng.random_range(min_offset..=max_offset);

    current_value + random_offset
}
