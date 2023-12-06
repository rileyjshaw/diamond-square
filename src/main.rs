// Inspiration: https://www.youtube.com/watch?v=uuroYYLYA-w
use cairo::{Context, Format, ImageSurface};
use clap::{parser::ValueSource, value_parser, Arg, Command};
use palette::{white_point::D65, IntoColor, Lab, Srgb};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::fs::File;
use std::time::Instant;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_DETAIL_LEVEL: u8 = 20;
const MAX_TILES_PER_SIDE: u64 = 1 << MAX_DETAIL_LEVEL;
const MAX_TILES_PER_GRID: u64 = MAX_TILES_PER_SIDE * MAX_TILES_PER_SIDE;

fn get_random_color(rng: &mut SmallRng) -> Lab<D65, f64> {
    // Generate random values for L, a, and b
    // Assuming L ranges from 0 to 100, a and b from -128 to 127
    let l: f64 = rng.gen_range(0.0..=100.0);
    let a: f64 = rng.gen_range(-128.0..=127.0);
    let b: f64 = rng.gen_range(-128.0..=127.0);

    Lab::new(l, a, b)
}

fn add_vectors(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.len() != b.len() {
        panic!("Vectors must be of the same length");
    }

    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

fn round(x: f64, n: u32) -> f64 {
    let power_of_10 = 10.0_f64.powi(n as i32);
    (x * power_of_10).round() / power_of_10
}

// Add a random position and color offset to a vertex.
fn introduce_entropy(
    rng: &mut SmallRng,
    vertex: (f64, f64, Option<Lab<D65, f64>>),
    max_position_offset_px: f64,
    position_offset_angle_range: Option<std::ops::Range<f64>>,
    max_color_offset_factor: f64,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    // The position offset is generated as polar coordinates. This removes the
    // square grid bias of random euclidean coordinates.
    let position_offset_angle_range = position_offset_angle_range.unwrap_or(0.0..2.0 * PI);
    let angle = rng.gen_range(position_offset_angle_range);
    let magnitude = rng.gen::<f64>() * max_position_offset_px;
    let x_offset = magnitude * angle.cos();
    let y_offset = magnitude * angle.sin();

    // The color offset is generated as a percentage of the vertex’s color.
    let l_offset = rng.gen_range(-max_color_offset_factor..=max_color_offset_factor) * 100.0;
    let a_offset = rng.gen_range(-max_color_offset_factor..=max_color_offset_factor) * 127.0;
    let b_offset = rng.gen_range(-max_color_offset_factor..=max_color_offset_factor) * 127.0;

    // Compute the new values.
    let x = vertex.0 + x_offset;
    let y = vertex.1 - y_offset; // Subtract y since the y-axis is flipped.
    let l = (vertex.2.unwrap().l + l_offset).clamp(0.0, 100.0);
    let a = (vertex.2.unwrap().a + a_offset).clamp(-128.0, 127.0);
    let b = (vertex.2.unwrap().b + b_offset).clamp(-128.0, 127.0);

    (x, y, Some(Lab::new(l, a, b)))
}

fn divide(
    vertex_positions: &mut Vec<(f64, f64, Option<Lab<D65, f64>>)>,
    tiles_per_side: u32,
    vertices_per_side: u32,
    px_per_step: f64,
    subsequent_position_offset_factor: f64,
    subsequent_color_offset_factor: f64,
    entropy_depth_position: u8,
    entropy_depth_color: u8,
    seed: u64,
    size: u32,
    mut max_position_offset_px: f64,
    mut max_color_offset_factor: f64,
    depth: u8,
) {
    if size < 2 {
        return;
    }

    let seed_offset = depth as u64 * MAX_TILES_PER_GRID;

    let half = size / 2;

    // Diminish the magnitude of the offsets as depth increases.
    if depth >= entropy_depth_position {
        max_position_offset_px *= subsequent_position_offset_factor;
    }
    if depth >= entropy_depth_color {
        max_color_offset_factor *= subsequent_color_offset_factor;
    }

    let n_square_iterations_xy = tiles_per_side / size;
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

                    (x, y, vertex)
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

                    (x, y, vertex)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(x, y, vertex)| {
            vertex_positions[get_vertex_index(x, y, vertices_per_side)] = vertex;
        });

    divide(
        vertex_positions,
        tiles_per_side,
        vertices_per_side,
        px_per_step,
        subsequent_position_offset_factor,
        subsequent_color_offset_factor,
        entropy_depth_position,
        entropy_depth_color,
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
    max_color_offset_factor: f64,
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

    let mut position_components_sum: Vec<f64> = [0.0, 0.0].to_vec(); // X, Y
    let mut color_components_sum = [0.0, 0.0, 0.0].to_vec(); // L, a, b
    let mut n_valid_colors = 0.0;
    for neighbor in neighbors {
        position_components_sum = add_vectors(&position_components_sum, &[neighbor.0, neighbor.1]);

        if let Some(color) = neighbor.2 {
            n_valid_colors += 1.0;
            color_components_sum = add_vectors(&color_components_sum, &[color.l, color.a, color.b]);
        }
    }
    // Divide positions by 4, since there are always 4 neighbors.
    let average_position: Vec<f64> = position_components_sum.iter().map(|&x| x / 4.0).collect();
    let average_color_components: Vec<f64> = color_components_sum
        .iter()
        .map(|&x| x / n_valid_colors)
        .collect();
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
    max_color_offset_factor: f64,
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

    let mut position_components_sum: Vec<f64> = [0.0, 0.0].to_vec(); // X, Y
    let mut color_components_sum = [0.0, 0.0, 0.0].to_vec(); // L, a, b
    let mut n_valid_colors = 0.0;
    for neighbor in neighbors {
        position_components_sum = add_vectors(&position_components_sum, &[neighbor.0, neighbor.1]);

        if let Some(color) = neighbor.2 {
            n_valid_colors += 1.0;
            color_components_sum = add_vectors(&color_components_sum, &[color.l, color.a, color.b]);
        }
    }
    // Divide positions by 4, since there are always 4 neighbors.
    let average_position: Vec<f64> = position_components_sum.iter().map(|&x| x / 4.0).collect();
    let average_color_components: Vec<f64> = color_components_sum
        .iter()
        .map(|&x| x / n_valid_colors)
        .collect();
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

// Helper enum to handle two types of return values.
enum RangeOrSingleValue {
    SingleValue(f64),
    Range(f64, f64),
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

fn populate_config_from_recreate_arg(config: &mut Config, config_string: &str) {
    // Clean up useless parts of the filename if present.
    let config_string = config_string
        .strip_prefix("output_")
        .unwrap_or(config_string);
    let config_string = config_string.strip_suffix(".png").unwrap_or(config_string);
    let config_string = config_string.strip_suffix(".jpg").unwrap_or(config_string);

    let parts: Vec<&str> = config_string.split('_').collect();
    let is_legacy_format = parts.len() == 8;
    if !is_legacy_format && parts.len() != 10 {
        panic!("Incorrect format for 'recreate' argument");
    }

    // Parse the parts. Add error handling for robustness.
    config.seed = Some(parts[0].parse::<u64>().expect("Invalid seed format"));
    config.pixels_per_side = Some(parts[1].parse::<u32>().expect("Invalid px format"));
    config.detail_level = Some(
        parts[2]
            .parse::<u8>()
            .expect("Invalid detail format")
            .min(MAX_DETAIL_LEVEL),
    );
    config.initial_position_offset_factor = Some(parse_range_or_single_value(parts[3]));
    config.subsequent_position_offset_factor = Some(parse_range_or_single_value(parts[4]));
    config.initial_color_offset_factor = Some(parse_range_or_single_value(parts[5]));
    config.subsequent_color_offset_factor = Some(parse_range_or_single_value(parts[6]));
    config.show_gaps = Some(parts[7].parse::<u8>().expect("Invalid gaps format") > 0);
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
    };
}

struct Config {
    seed: Option<u64>,
    pixels_per_side: Option<u32>,
    detail_level: Option<u8>,
    initial_position_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    subsequent_position_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    initial_color_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    subsequent_color_offset_factor: Option<Result<RangeOrSingleValue, String>>,
    show_gaps: Option<bool>,
    entropy_depth_position: Option<u8>,
    entropy_depth_color: Option<u8>,
}

fn main() {
    let mut rng = SmallRng::from_entropy();

    // Halloween, also when I got my appendix removed.
    let oct_31_2023: SystemTime = UNIX_EPOCH + Duration::from_secs(1698710400);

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
            .help("A percentage or range.\n\tLow: colors defined by the corners.\n\tHigh: distinct inner colors.\n")
            .default_value("[0.3,1.0]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("subsequent color offset factor")
            .short('z')
            .long("subsequent-color-offset")
            .aliases(&["cn", "subsequent-colour-offset"])
            .help("A percentage or range:\n\tLow: unbroken stretches of uniform color.\n\tHigh: more color variation.\n")
            .default_value("[0.25,0.8]")
            .value_parser(value_parser!(String)))
        .arg(Arg::new("show gaps")
            .short('g')
            .long("gaps")
            .help("Show gaps between tiles.\n\tWith gaps: light, dreamy.\n\tWithout gaps: dark, vibrant.")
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
            .long("entropy-depth-position")
            .visible_alias("edp")
            .help("The depth at which initial position offset factors start to diminish.")
            .default_value("0")
            .value_parser(value_parser!(u8)))
        .arg(Arg::new("entropy depth (color)")
            .long("entropy-depth-color")
            .visible_alias("edc")
            .alias("entropy-depth-colour")
            .help("The depth at which initial color offset factors start to diminish.")
            .default_value("1")
            .value_parser(value_parser!(u8)))
        .arg(Arg::new("open image")
            .short('o')
            .long("open")
            .help("Show images in Preview after creation.")
            .action(clap::ArgAction::SetTrue))
        .get_matches();

    let mut config = Config {
        seed: None,
        pixels_per_side: None,
        detail_level: None,
        initial_position_offset_factor: None,
        subsequent_position_offset_factor: None,
        initial_color_offset_factor: None,
        subsequent_color_offset_factor: None,
        show_gaps: None,
        entropy_depth_position: None,
        entropy_depth_color: None,
    };

    if let Some(recreate_arg) = matches.get_one::<String>("recreate") {
        populate_config_from_recreate_arg(&mut config, recreate_arg);
    }

    if config.seed.is_none() {
        config.seed = matches.get_one::<u64>("seed").copied();
    }

    if config.pixels_per_side.is_none()
        || matches
            .value_source("pixels per side")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.pixels_per_side = matches.get_one::<u32>("pixels per side").copied();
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
        config.initial_color_offset_factor = Some(parse_range_or_single_value(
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
        config.subsequent_color_offset_factor = Some(parse_range_or_single_value(
            matches
                .get_one::<String>("subsequent color offset factor")
                .unwrap(),
        ));
    }

    if config.show_gaps.is_none()
        || matches
            .value_source("show gaps")
            .is_some_and(|source| source == ValueSource::CommandLine)
    {
        config.show_gaps = Some(matches.get_flag("show gaps"));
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

    let n_iterations = matches.get_one::<u32>("loop").map_or_else(
        || 1,                                                            // Default if --loop is unset
        |&loop_value| if loop_value > 0 { loop_value } else { 1 << 31 }, // Transform "0" to 2^31
    );

    let open_image = matches.get_flag("open image");

    let (px, detail, gaps, edp, edc) = (
        config.pixels_per_side.unwrap(),
        config.detail_level.unwrap(),
        config.show_gaps.unwrap(),
        config.entropy_depth_position.unwrap(),
        config.entropy_depth_color.unwrap(),
    );

    for _ in 0..n_iterations {
        let seed = config.seed.unwrap_or_else(|| {
            // Use the current system time as a seed if None.
            SystemTime::now()
                .duration_since(oct_31_2023)
                .expect("Time went backwards.")
                .as_millis() as u64
        });

        let p0 = match config.initial_position_offset_factor.as_ref().unwrap() {
            Ok(RangeOrSingleValue::SingleValue(value)) => *value,
            Ok(RangeOrSingleValue::Range(start, end)) => round(rng.gen_range(*start..=*end), 3),
            Err(err) => panic!("{}", err),
        };
        let pn = match config.subsequent_position_offset_factor.as_ref().unwrap() {
            Ok(RangeOrSingleValue::SingleValue(value)) => *value,
            Ok(RangeOrSingleValue::Range(start, end)) => round(rng.gen_range(*start..=*end), 3),
            Err(err) => panic!("{}", err),
        };
        let c0 = match config.initial_color_offset_factor.as_ref().unwrap() {
            Ok(RangeOrSingleValue::SingleValue(value)) => *value,
            Ok(RangeOrSingleValue::Range(start, end)) => round(rng.gen_range(*start..=*end), 3),
            Err(err) => panic!("{}", err),
        };
        let cn = match config.subsequent_color_offset_factor.as_ref().unwrap() {
            Ok(RangeOrSingleValue::SingleValue(value)) => *value,
            Ok(RangeOrSingleValue::Range(start, end)) => round(rng.gen_range(*start..=*end), 3),
            Err(err) => panic!("{}", err),
        };

        draw(px, detail, p0, pn, c0, cn, gaps, seed, edp, edc, open_image);
    }
}

fn get_vertex_index(x: u32, y: u32, vertices_per_side: u32) -> usize {
    (x + y * vertices_per_side) as usize
}

fn draw(
    px_per_side: u32,
    detail_level: u8,
    initial_position_offset_factor: f64,
    subsequent_position_offset_factor: f64,
    initial_color_offset_factor: f64,
    subsequent_color_offset_factor: f64,
    should_show_gaps: bool,
    seed: u64,
    entropy_depth_position: u8,
    entropy_depth_color: u8,
    should_open_image: bool,
) {
    // Start the timer.
    let program_timer = Instant::now();
    let mut section_timer = Instant::now();

    let mut rng = SmallRng::seed_from_u64(seed);

    // Derived constants:
    let tiles_per_side: u32 = 1 << detail_level; // Must be a power of 2.
    let vertices_per_side: u32 = tiles_per_side + 1;
    let px_per_step: f64 = px_per_side as f64 / tiles_per_side as f64;
    let initial_position_offset_px: f64 = px_per_side as f64 * initial_position_offset_factor;

    let mut vertex_positions: Vec<(f64, f64, Option<Lab<D65, f64>>)> =
        vec![(0.0, 0.0, None); (vertices_per_side as u64 * vertices_per_side as u64) as usize];

    let surface = ImageSurface::create(Format::ARgb32, px_per_side as i32, px_per_side as i32)
        .expect("Failed to create a surface");

    // Create a context for the surface.
    let cr = Context::new(&surface).expect("Failed to create a context");

    // Set the color for the background.
    cr.set_source_rgb(1.0, 1.0, 1.0);
    cr.paint().expect("Failed to paint the background");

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
    vertex_positions[get_vertex_index(0, 0, vertices_per_side)] = introduce_entropy(
        &mut rng,
        (0.0, 0.0, Some(c1)),
        initial_position_offset_px,
        Some(PI / 2.0..PI),
        0.0,
    );
    vertex_positions[get_vertex_index(tiles_per_side, 0, vertices_per_side)] = introduce_entropy(
        &mut rng,
        (px_per_side as f64, 0.0, Some(c2)),
        initial_position_offset_px,
        Some(0.0..PI / 2.0),
        0.0,
    );
    vertex_positions[get_vertex_index(tiles_per_side, tiles_per_side, vertices_per_side)] =
        introduce_entropy(
            &mut rng,
            (px_per_side as f64, px_per_side as f64, Some(c3)),
            initial_position_offset_px,
            Some(3.0 * PI / 2.0..2.0 * PI),
            0.0,
        );
    vertex_positions[get_vertex_index(0, tiles_per_side, vertices_per_side)] = introduce_entropy(
        &mut rng,
        (0.0, px_per_side as f64, Some(c4)),
        initial_position_offset_px,
        Some(PI..3.0 * PI / 2.0),
        0.0,
    );

    // Calculate the rest of the vertex positions using the diamond-square algorithm.
    divide(
        &mut vertex_positions,
        tiles_per_side,
        vertices_per_side,
        px_per_step,
        subsequent_position_offset_factor,
        subsequent_color_offset_factor,
        entropy_depth_position,
        entropy_depth_color,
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

    for y in 0..tiles_per_side {
        for x in 0..tiles_per_side {
            // The polygon’s position and color are defined by 4 enclosing vertices.
            let p1 = vertex_positions[get_vertex_index(x, y, vertices_per_side)];
            let p2 = vertex_positions[get_vertex_index(x + 1, y, vertices_per_side)];
            let p3 = vertex_positions[get_vertex_index(x + 1, y + 1, vertices_per_side)];
            let p4 = vertex_positions[get_vertex_index(x, y + 1, vertices_per_side)];

            // Then draw the polygon.
            cr.move_to(p1.0, p1.1);
            cr.line_to(p2.0, p2.1);
            cr.line_to(p3.0, p3.1);
            cr.line_to(p4.0, p4.1);
            cr.close_path(); // Close the path to create the last line.

            // Just take the color of the first vertex.
            let lab_64_color: Lab<D65, f64> = p1.2.unwrap();
            let lab_32_color: Lab<D65, f32> = Lab::<D65, f32>::new(
                lab_64_color.l as f32,
                lab_64_color.a as f32,
                lab_64_color.b as f32,
            );
            let rgb_color: Srgb = lab_32_color.into_color();
            cr.set_source_rgb(
                rgb_color.red.into(),
                rgb_color.green.into(),
                rgb_color.blue.into(),
            );

            // By just filling the polygons without a stroke, subtle light
            // traces appear around the edges of each polygon. It looks pretty
            // good.
            if should_show_gaps {
                cr.fill().expect("Failed to fill");
            } else {
                cr.fill_preserve().expect("Failed to fill");
                cr.stroke().expect("Failed to stroke");
            }
        }
    }

    println!(
        "Drawing complete (Δ {:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );

    // Save the surface with the seed and config values in the filename.
    let settings_string = format!(
        "{}_{}_{}_{}_{}_{}_{}_{}_{}",
        px_per_side,
        detail_level,
        initial_position_offset_factor,
        subsequent_position_offset_factor,
        initial_color_offset_factor,
        subsequent_color_offset_factor,
        should_show_gaps as u8,
        entropy_depth_position,
        entropy_depth_color,
    );
    let filename = format!("output_{}_{}.png", seed, settings_string);
    let mut file = File::create(&filename).expect("Failed to create file");
    match surface.write_to_png(&mut file) {
        Ok(_) => println!("File saved to {}", filename),
        Err(err) => println!("Error saving file: {}", err),
    }

    // Print a completion message.
    println!(
        "Image generation complete (Σ {:.2} sec).\n",
        program_timer.elapsed().as_secs_f64()
    );

    // Open the image in Preview.
    if should_open_image {
        if let Err(e) = std::process::Command::new("open").arg(filename).status() {
            eprintln!("Failed to open the file: {}", e);
        }
    }
}
