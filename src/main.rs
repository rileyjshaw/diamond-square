// Inspiration: https://www.youtube.com/watch?v=uuroYYLYA-w
use cairo::{Context, Format, ImageSurface};
use palette::{white_point::D65, IntoColor, Lab, Srgb};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::boxed::Box;
use std::f64::consts::PI;
use std::fs::File;
use std::process::Command;
use std::time::Instant;
use std::time::{SystemTime, UNIX_EPOCH};

// Configurable parameters.
//
// Defines output resolution.
const PX_PER_SIDE: u32 = 8000;
// Lower = faster.
// Higher = more detail.
const DETAIL: u8 = 14;
// Lower = more square.
// Higher = more twisted.
const INITIAL_POSITION_OFFSET_PERCENT: f64 = 0.8;
// Lower = less chaotic; "2d", like a gradient or watercolor spill.
// Higher = more chaotic; "3d", like a landscape.
const POSITION_OFFSET_REDUCTION_FACTOR: f64 = 0.4;
// Lower = image colors primarily defined by the four random corner colors.
// Higher = more extreme color variation and distinct colors in the center.
const INITIAL_COLOR_OFFSET_PERCENT: f64 = 0.5;
// Lower = more uniform colors across neighboring tiles.
// Higher = more color variation even at the small scale.
const COLOR_OFFSET_REDUCTION_FACTOR: f64 = 0.64;
// true = lighter, dreamier, closer to the source material.
// false = darker, more vibrant, more saturated.
const DRAW_OUTLINES: bool = false;

// Derived.
const TILES_PER_SIDE: u32 = 1 << DETAIL; // Must be a power of 2.
const VERTICES_PER_SIDE: u32 = TILES_PER_SIDE + 1;
const PX_PER_STEP: f64 = PX_PER_SIDE as f64 / TILES_PER_SIDE as f64;
const INITIAL_POSITION_OFFSET_PX: f64 = PX_PER_SIDE as f64 * INITIAL_POSITION_OFFSET_PERCENT;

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

// Add a random position and color offset to a vertex.
fn introduce_entropy(
    rng: &mut SmallRng,
    vertex: (f64, f64, Option<Lab<D65, f64>>),
    max_position_offset_px: f64,
    position_offset_angle_range: Option<std::ops::Range<f64>>,
    max_color_offset_percent: f64,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    // The position offset is generated as polar coordinates. This removes the
    // square grid bias of random euclidean coordinates.
    let position_offset_angle_range = position_offset_angle_range.unwrap_or(0.0..2.0 * PI);
    let angle = rng.gen_range(position_offset_angle_range);
    let magnitude = rng.gen::<f64>() * max_position_offset_px;
    let x_offset = magnitude * angle.cos();
    let y_offset = magnitude * angle.sin();

    // The color offset is generated as a percentage of the vertex’s color.
    let l_offset = rng.gen_range(-max_color_offset_percent..=max_color_offset_percent) * 100.0;
    let a_offset = rng.gen_range(-max_color_offset_percent..=max_color_offset_percent) * 127.0;
    let b_offset = rng.gen_range(-max_color_offset_percent..=max_color_offset_percent) * 127.0;

    // Compute the new values.
    let x = vertex.0 + x_offset;
    let y = vertex.1 - y_offset; // Subtract y since the y-axis is flipped.
    let l = (vertex.2.unwrap().l + l_offset).clamp(0.0, 100.0);
    let a = (vertex.2.unwrap().a + a_offset).clamp(-128.0, 127.0);
    let b = (vertex.2.unwrap().b + b_offset).clamp(-128.0, 127.0);

    (x, y, Some(Lab::new(l, a, b)))
}

fn divide(
    vertex_positions: &mut [[(f64, f64, Option<Lab<D65, f64>>); VERTICES_PER_SIDE as usize]],
    seed: u64,
    size: u32,
    max_position_offset_px: f64,
    max_color_offset_percent: f64,
) {
    if size < 2 {
        return;
    }

    let half = size / 2;

    let n_square_iterations_xy = TILES_PER_SIDE / size;
    let results: Vec<_> = (0..n_square_iterations_xy)
        .into_par_iter()
        .flat_map(|y_idx| {
            let y = half + y_idx * size;
            (0..n_square_iterations_xy)
                .into_par_iter()
                .map(|x_idx| {
                    let x = half + x_idx * size;
                    let mut local_rng =
                        SmallRng::seed_from_u64(seed + (x + y * TILES_PER_SIDE) as u64);

                    let vertex = square(
                        vertex_positions,
                        &mut local_rng,
                        x as i32,
                        y as i32,
                        half as i32,
                        max_position_offset_px,
                        max_color_offset_percent,
                    );

                    (x as usize, y as usize, vertex)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for (x, y, vertex) in results {
        vertex_positions[x][y] = vertex;
    }

    let n_diamond_iterations_y = TILES_PER_SIDE / half;
    let results: Vec<_> = (0..=n_diamond_iterations_y)
        .into_par_iter()
        .flat_map(|y_idx| {
            let y = y_idx * half;
            let x_start = (y + half) % size;
            let n_diamond_iterations_x = (TILES_PER_SIDE - x_start) / size;
            (0..=n_diamond_iterations_x)
                .into_par_iter()
                .map(|x_idx| {
                    let x = x_start + x_idx * size;
                    let mut local_rng =
                        SmallRng::seed_from_u64(seed + (x + y * TILES_PER_SIDE) as u64);

                    let vertex = diamond(
                        vertex_positions,
                        &mut local_rng,
                        x as i32,
                        y as i32,
                        half as i32,
                        max_position_offset_px,
                        max_color_offset_percent,
                    );

                    (x as usize, y as usize, vertex)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for (x, y, vertex) in results {
        vertex_positions[x][y] = vertex;
    }

    divide(
        vertex_positions,
        seed,
        half,
        max_position_offset_px * POSITION_OFFSET_REDUCTION_FACTOR,
        max_color_offset_percent * COLOR_OFFSET_REDUCTION_FACTOR,
    );
}

fn square(
    vertex_positions: &[[(f64, f64, Option<Lab<D65, f64>>); VERTICES_PER_SIDE as usize]],
    rng: &mut SmallRng,
    x: i32,
    y: i32,
    size: i32,
    max_position_offset_px: f64,
    max_color_offset_percent: f64,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    let neighbor_locations = [
        (x - size, y - size), // Upper left.
        (x + size, y - size), // Upper right.
        (x + size, y + size), // Lower right.
        (x - size, y + size), // Lower left.
    ];
    let neighbors = neighbor_locations.iter().map(|&(nx, ny)| {
        if nx < 0 || nx > TILES_PER_SIDE as i32 || ny < 0 || ny > TILES_PER_SIDE as i32 {
            (nx as f64 * PX_PER_STEP, ny as f64 * PX_PER_STEP, None)
        } else {
            vertex_positions[nx as usize][ny as usize]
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
        max_color_offset_percent,
    )
}

fn diamond(
    vertex_positions: &[[(f64, f64, Option<Lab<D65, f64>>); VERTICES_PER_SIDE as usize]],
    rng: &mut SmallRng,
    x: i32,
    y: i32,
    size: i32,
    max_position_offset_px: f64,
    max_color_offset_percent: f64,
) -> (f64, f64, Option<Lab<D65, f64>>) {
    let neighbor_locations = [
        (x, y - size), // Top.
        (x + size, y), // Right.
        (x, y + size), // Bottom.
        (x - size, y), // Left.
    ];
    let neighbors = neighbor_locations.iter().map(|&(nx, ny)| {
        if nx < 0 || nx > TILES_PER_SIDE as i32 || ny < 0 || ny > TILES_PER_SIDE as i32 {
            (nx as f64 * PX_PER_STEP, ny as f64 * PX_PER_STEP, None)
        } else {
            vertex_positions[nx as usize][ny as usize]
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
        max_color_offset_percent,
    )
}

fn main() {
    // Start the timer.
    let program_timer = Instant::now();
    let mut section_timer = Instant::now();

    // Use the current system time as a seed.
    let now = SystemTime::now();
    let since_the_epoch = now
        .duration_since(UNIX_EPOCH)
        .expect("Time went backwards.");
    let seed = since_the_epoch.as_secs();

    let mut rng = SmallRng::seed_from_u64(seed);

    // Create a 2d array of position tuples. This is a bit involved, because
    // arrays are created on the stack by default. Box moves it to the heap,
    // but it’s still *initialized* on the stack then moved over. So anything
    // over ~1022x1022 elements will cause a segfault when initialized. Vecs go
    // on the heap, so we make one of those then convert it to a boxed slice.
    let default_vertex_position_row =
        [(0.0, 0.0, Some(Lab::new(0.0, 0.0, 0.0))); VERTICES_PER_SIDE as usize];
    let vertex_positions: Vec<[(f64, f64, Option<Lab<D65, f64>>); VERTICES_PER_SIDE as usize]> =
        vec![default_vertex_position_row; VERTICES_PER_SIDE as usize];
    // Shadow the vector; we don’t need it after converting it to an array.
    let mut vertex_positions: Box<
        [[(f64, f64, Option<Lab<D65, f64>>); VERTICES_PER_SIDE as usize]],
    > = vertex_positions.into_boxed_slice();

    let surface = ImageSurface::create(Format::ARgb32, PX_PER_SIDE as i32, PX_PER_SIDE as i32)
        .expect("Failed to create a surface");

    // Create a context for the surface.
    let cr = Context::new(&surface).expect("Failed to create a context");

    // Set the color for the background.
    cr.set_source_rgb(1.0, 1.0, 1.0);
    cr.paint().expect("Failed to paint the background");

    println!(
        "Initialization complete ({:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );
    section_timer = Instant::now();

    // Initialize the vertex positions and colors for each corner.
    let c1 = get_random_color(&mut rng);
    let c2 = get_random_color(&mut rng);
    let c3 = get_random_color(&mut rng);
    let c4 = get_random_color(&mut rng);
    vertex_positions[0][0] = introduce_entropy(
        &mut rng,
        (0.0, 0.0, Some(c1)),
        INITIAL_POSITION_OFFSET_PX,
        Some(PI / 2.0..PI),
        0.0,
    );
    vertex_positions[TILES_PER_SIDE as usize][0] = introduce_entropy(
        &mut rng,
        (PX_PER_SIDE as f64, 0.0, Some(c2)),
        INITIAL_POSITION_OFFSET_PX,
        Some(0.0..PI / 2.0),
        0.0,
    );
    vertex_positions[TILES_PER_SIDE as usize][TILES_PER_SIDE as usize] = introduce_entropy(
        &mut rng,
        (PX_PER_SIDE as f64, PX_PER_SIDE as f64, Some(c3)),
        INITIAL_POSITION_OFFSET_PX,
        Some(3.0 * PI / 2.0..2.0 * PI),
        0.0,
    );
    vertex_positions[0][TILES_PER_SIDE as usize] = introduce_entropy(
        &mut rng,
        (0.0, PX_PER_SIDE as f64, Some(c4)),
        INITIAL_POSITION_OFFSET_PX,
        Some(PI..3.0 * PI / 2.0),
        0.0,
    );

    // Calculate the rest of the vertex positions using the diamond-square algorithm.
    divide(
        &mut vertex_positions,
        seed,
        TILES_PER_SIDE,
        INITIAL_POSITION_OFFSET_PX * POSITION_OFFSET_REDUCTION_FACTOR,
        INITIAL_COLOR_OFFSET_PERCENT,
    );

    println!(
        "Position calculation complete ({:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );
    section_timer = Instant::now();

    for y in 0..TILES_PER_SIDE {
        for x in 0..TILES_PER_SIDE {
            // The polygon’s position and color are defined by 4 enclosing vertices.
            let p1 = vertex_positions[x as usize][y as usize];
            let p2 = vertex_positions[(x + 1) as usize][y as usize];
            let p3 = vertex_positions[(x + 1) as usize][(y + 1) as usize];
            let p4 = vertex_positions[x as usize][(y + 1) as usize];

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

            // Then draw the polygon.
            cr.move_to(p1.0, p1.1);
            cr.line_to(p2.0, p2.1);
            cr.line_to(p3.0, p3.1);
            cr.line_to(p4.0, p4.1);
            cr.close_path(); // Close the path to create the last line.

            // By just filling the polygons without a stroke, subtle light traces appear
            // around the edges of each polygon. It actually looks pretty good.
            if DRAW_OUTLINES {
                cr.fill_preserve().expect("Failed to fill");
                cr.stroke().expect("Failed to stroke");
            } else {
                cr.fill().expect("Failed to fill");
            }
        }
    }

    println!(
        "Drawing complete ({:.2} sec)",
        section_timer.elapsed().as_secs_f64()
    );

    // Save the surface to an image file with the seed in the filename.
    let settings_string = format!(
        "{}_{}_{}_{}_{}_{}_{}",
        PX_PER_SIDE,
        DETAIL,
        INITIAL_POSITION_OFFSET_PERCENT,
        POSITION_OFFSET_REDUCTION_FACTOR,
        INITIAL_COLOR_OFFSET_PERCENT,
        COLOR_OFFSET_REDUCTION_FACTOR,
        DRAW_OUTLINES as u8,
    );
    let filename = format!("output_{}_{}.png", seed, settings_string);
    let mut file = File::create(&filename).expect("Failed to create file");
    match surface.write_to_png(&mut file) {
        Ok(_) => println!("File saved to {}", filename),
        Err(err) => println!("Error saving file: {}", err),
    }

    // Print a completion message.
    println!(
        "Image saved to {}; completed in {:.2} seconds.",
        filename,
        program_timer.elapsed().as_secs_f64()
    );

    // Open the image in Preview.
    if let Err(e) = Command::new("open").arg(filename).status() {
        eprintln!("Failed to open the file: {}", e);
    }
}
