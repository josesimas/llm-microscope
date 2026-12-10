//! The 3D view: every weight, or every group of weights when zoomed out, is a column whose
//! height is the value that the flat view shows as a colour.
//!
//! It draws the same tiles as the flat canvas, a few levels coarser so that a column is a few
//! pixels wide. The columns are instances of one box, drawn by the GPU into a picture of the
//! canvas's size with its own depth buffer, which egui then shows like any other image.

use super::Doc;
use super::canvas::{Canvas, Explained, FrameInfo, ViewSettings, activation, views_for};
use eframe::egui_wgpu::{self, wgpu};
use egui::{Color32, FontId, Rect, Sense, pos2, vec2};
use llm_microscope::layout::{Coil, Helix, Plant, Sphere, Stem};
use llm_microscope::mapping::{Colormap, Display, Highlight, Mapping, Scope};
use llm_microscope::pyramid::{STORED_LEVEL, TILE, TensorStats, Tile, TileKey, View, WHOLE};
use std::collections::HashMap;
use std::sync::Arc;

/// Vertical field of view.
const FOV: f32 = 0.6;
/// Columns are at least this many pixels wide where the camera looks.
const COLUMN_PX: f64 = 4.0;
/// The same for lines, which are drawn as wide as their cell so that no gap is left between them.
const LINE_PX: f64 = 1.0;
/// The same on a coiled ribbon, which is only a few columns wide when all of it is in view,
/// and on a sphere.
const COIL_PX: f64 = 2.0;
/// How far a column of height 1 stands out from a coiled ribbon at most, as a part of the
/// width of the ribbon.
const COIL_RELIEF: f64 = 0.1;
/// How far a column of height 1 stands out from a sphere at most, as a part of its radius.
const SPHERE_RELIEF: f64 = 0.015;
/// How far a column of height 1 stands out from a stem of a plant at most, as a part of the
/// radius of the thinnest stem at its end.
const STEM_RELIEF: f64 = 0.12;
/// The ground drawn reaches this many times further than the flat view would show.
const REACH: f64 = 1.8;
/// Tiles turned into columns per frame at most, to keep the view moving.
const BUILDS_PER_FRAME: u32 = 24;
/// Tiles drawn per frame at most.
const MAX_DRAWS: usize = 4096;
const SAMPLES: u32 = 4;
const COLOUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

const SHADER: &str = r#"
// How thick a stem of a plant is at its root, as a part of how thick it is at its end. The same
// as `STEM_ROOT` of the layout.
const STEM_ROOT: f32 = 0.06;
struct Globals {
    view_proj: mat4x4<f32>,
    // x: world height of a column of height 1. w: 1 when columns are drawn as lines, and then
    // y, z: the direction on the ground that runs across the screen.
    params: vec4<f32>,
    // Where the weights are a spiral that climbs. x: how far one turn of it descends.
    // y: 0 for no such spiral, 1 for a square one, 2 for a round one.
    // Where they are a coiled ribbon, y is 3. x: how far the ribbon descends per unit of its
    // length. z: the radius of the cylinder it is coiled around. w: how far from the axis of
    // the cylinder the point the camera looks at is.
    // Where they are wrapped around a sphere, y is 4. x: the radius of the sphere. z: how far
    // below its surface the point the camera looks at is.
    // Where they are a plant, y is 5. x: the radius of the sphere that its base is a slice of.
    helix: vec4<f32>,
    // x: how far from the axis of a coiled ribbon the camera is, along the ground.
    coil: vec4<f32>,
    // x, y: the sine and cosine of the angle at which the camera stands above the equator of a
    // sphere, as seen from its middle.
    sphere: vec4<f32>,
    // The direction that is up on the screen.
    up: vec4<f32>,
    // Where the middle of the base of a plant is, from the point the camera looks at.
    plant: vec4<f32>,
    // Where the camera is, from the point it looks at.
    eye: vec4<f32>,
    // x, y, z: the direction to the light. w: how strongly it shades, 1 being the usual.
    light: vec4<f32>,
};
struct TileInfo {
    // Corner of the tile relative to the point the camera looks at.
    origin: vec2<f32>,
    // Size of one column on the ground.
    cell: vec2<f32>,
    // x: how high the ground of the tile floats above the point the camera looks at; for a
    // spiral that climbs, how high its middle does. z, w: the corner of the tile relative to
    // the middle of such a spiral.
    //
    // A tile of a coiled ribbon is placed otherwise. origin: the angle around the cylinder at
    // which the tile starts, counted from the camera, and how high the upper edge of the ribbon
    // is there above the point looked at. lift.x: how far across the ribbon the tile starts.
    // lift.y: how far along the ribbon it may reach. lift.z, w: how far across the ribbon its
    // stretch of ribbon starts and ends.
    //
    // A tile of a sphere is placed otherwise again. origin: the angle around the sphere at
    // which the tile starts, counted from the camera, and how far down the axis it starts,
    // counted from the height of the camera, as a part of the whole axis. cell: what one column
    // adds to the former and one row to the latter. lift.x, y: how far the tile starts from the
    // top pole and from the bottom one, as parts of the axis. lift.z, w: how far around and
    // down the tile may reach.
    //
    // A tile of a stem of a plant is placed otherwise once more. origin.x: the side the stem
    // bends over to, as an angle around the plant. lift.z, w: the corner of the tile relative
    // to the middle of the disc that is wound around the stem.
    lift: vec4<f32>,
    // For a tile of a stem of a plant. x: the turns the helix makes from the root to the end.
    // y: the length of the stem. z: its radius at the end. w: how far from upright its end has
    // turned. All 0 for every other tile, also for those of the base of a plant: of such a
    // tile lift.z, w is the corner relative to the middle of the disc of the base.
    stem: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<uniform> tile: TileInfo;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec3<f32>,
};

// How many turns a spiral has made from its middle where it passes a point, given relative to
// the middle. The same as `Helix::turns` of the layout.
fn turns(at: vec2<f32>) -> f32 {
    if globals.helix.y > 1.5 {
        let far = length(at);
        if far < 1e-6 {
            return 0.0;
        }
        return far + fract(atan2(-at.y, at.x) / 6.2831853);
    }
    let k = max(abs(at.x), abs(at.y));
    if k <= 0.0 {
        return 0.0;
    }
    var along = 6.0 * k + (at.x + k);
    if at.x == k && at.y < k {
        along = k - at.y;
    } else if at.y == -k {
        along = 2.0 * k + (k - at.x);
    } else if at.x == -k {
        along = 4.0 * k + (at.y + k);
    }
    return k + along / (8.0 * k);
}

// How brightly the side of a climbing spiral that a point lies on is lit, so that the sides of
// the pyramid and the roundness of the cone can be told.
fn facing(at: vec2<f32>) -> f32 {
    var out = vec2<f32>(0.0, 0.0);
    if globals.helix.y > 1.5 {
        out = at / max(length(at), 1e-6);
    } else if abs(at.x) > abs(at.y) {
        out.x = sign(at.x);
    } else {
        out.y = sign(at.y);
    }
    return 0.86 + 0.16 * dot(out, globals.light.xz);
}

@vertex
fn vs(
    @location(0) corner: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) cell: vec2<f32>,
    @location(3) height: f32,
    @location(4) colour: vec4<f32>,
) -> Out {
    let line = globals.params.w > 0.5;
    let coiled = globals.helix.y > 2.5 && globals.helix.y < 3.5;
    let wrapped = globals.helix.y > 3.5 && globals.helix.y < 4.5;
    let stemmed = globals.helix.y > 4.5 && tile.stem.x > 0.0;
    var ground = tile.lift.x;
    var lit = 1.0;
    if globals.helix.y > 0.5 && globals.helix.y < 2.5 {
        // Every corner stands on the spiral where it is, so that the columns join into one
        // slope; a line stands on it with its middle.
        let on = select(corner.xz, vec2<f32>(0.5, 0.5), line);
        let at = tile.lift.zw + (cell + on) * tile.cell;
        ground -= turns(at) * globals.helix.x;
        lit = facing(at);
    }
    var p = vec3<f32>(
        tile.origin.x + (cell.x + corner.x) * tile.cell.x,
        ground + corner.y * height * globals.params.x,
        tile.origin.y + (cell.y + corner.z) * tile.cell.y,
    );
    if coiled {
        // Every corner lies on the cylinder where it is, so the ribbon is round however large
        // its columns are. They stand out from it, and none reaches past its stretch of ribbon.
        let radius = globals.helix.z;
        let along = min((cell.x + corner.x) * tile.cell.x, tile.lift.y);
        let across = clamp(tile.lift.x + (cell.y + corner.z) * tile.cell.y, tile.lift.z, tile.lift.w);
        let angle = tile.origin.x + along / radius;
        let far = radius + corner.y * height * globals.params.x;
        // Sideways as the camera sees it, and towards the camera from the point it looks at.
        // The latter is worked out so that it stays exact close to that point.
        let half = sin(angle * 0.5);
        let sideways = far * sin(angle);
        let towards = far - globals.helix.w - 2.0 * far * half * half;
        let right = globals.params.yz;
        p = vec3<f32>(
            sideways * right.x - towards * right.y,
            tile.origin.y - globals.helix.x * along - across,
            sideways * right.y + towards * right.x,
        );
        // Lit from one side, and darker where the inside of the ribbon is seen: on the part
        // of the cylinder that faces away from the camera.
        let out = vec2<f32>(sin(angle) * right.x - cos(angle) * right.y, sin(angle) * right.y + cos(angle) * right.x);
        lit = 0.8 + 0.23 * dot(out, globals.light.xz);
        if globals.coil.x * cos(angle) < radius {
            lit *= 0.72;
        }
    } else if wrapped {
        // Every corner lies on the sphere where it is, so it is round however large its
        // columns are. They stand out from it, and none reaches past its tile. A line would
        // be seen from its end, so in place of it the cell is drawn as a patch of the surface.
        let radius = globals.helix.x;
        let on = select(corner.xz, corner.xy, line);
        let step = min((cell + on) * tile.cell, tile.lift.zw);
        let angle = tile.origin.x + step.x;
        // How far up the axis the corner is and how far out from it, on a sphere of radius 1.
        // Worked out from both poles, so that it is exact close to either.
        let down = tile.lift.x + step.y;
        let rest = tile.lift.y - step.y;
        let north = rest - down;
        let out = 2.0 * sqrt(max(down * rest, 0.0));
        // The same for the place under the camera, and how the corner differs from it. All
        // that follows is worked out from the differences, so that it stays exact close to
        // the camera however large the sphere is.
        let eye_north = globals.sphere.x;
        let eye_out = globals.sphere.y;
        let rise = -2.0 * (tile.origin.y + step.y);
        let wider = -rise * (eye_north + north) / max(out + eye_out, 1e-20);
        let half = sin(angle * 0.5);
        let turned = 2.0 * out * half * half;
        // Where the corner is as the camera sees it: sideways, upwards, and towards the camera
        // from the place under it.
        let sideways = out * sin(angle);
        let upwards = eye_out * rise - eye_north * wider + eye_north * turned;
        let towards = -0.5 * (rise * rise + wider * wider) - eye_out * turned;
        let far = radius + select(corner.y * height * globals.params.x, 0.0, line);
        let right = vec3<f32>(globals.params.y, 0.0, globals.params.z);
        let up = globals.up.xyz;
        p = right * (far * sideways) + up * (far * upwards)
            + cross(right, up) * (far * towards + (far - radius) + globals.helix.z);
        // Lit softly from the upper left of the camera, so that it reads as a ball from
        // every side.
        // Lit softly, so that it reads as a ball from every side.
        let sun = vec3<f32>(dot(globals.light.xyz, right), dot(globals.light.xyz, up), dot(globals.light.xyz, cross(right, up)));
        let facing = dot(vec3<f32>(sideways, upwards, 1.0 + towards), sun);
        lit = 0.5 + 0.5 * clamp(facing, 0.0, 1.0);
    } else if stemmed {
        // Every corner lies on the stem where it is: the rings of the disc are the turns of a
        // helix around it. A corner is on the turn that the middle of its cell is on, also
        // where one ring ends and the next begins. As on a sphere, a line is drawn as a patch.
        let on = select(corner.xz, corner.xy, line);
        let at = tile.lift.zw + (cell + on) * tile.cell;
        let mid = tile.lift.zw + (cell + vec2<f32>(0.5, 0.5)) * tile.cell;
        var round = fract(atan2(-mid.y, mid.x + 1e-6) / 6.2831853);
        let more = fract(atan2(-at.y, at.x) / 6.2831853) - round;
        round += more - floor(more + 0.5);
        // How far along the stem that is, and where the middle of the stem is there: on an arc
        // that starts upright at the middle of the base. The same as `Stem::at` of the layout.
        // Zoomed out, the innermost cell is many rings wide: the helix is pulled towards the
        // root by most of a cell, so that the stem starts on the base and not above it.
        let pulled = 0.75 * (max(tile.cell.x, tile.cell.y) - 1.0);
        let turns = max(length(at) + round - pulled, 0.0) / max(tile.stem.x - pulled, 1.0);
        let along = pow(clamp(turns, 0.0, 1.0), 0.6666667);
        let bend = tile.stem.w * along;
        let arc = tile.stem.y / tile.stem.w;
        let half = sin(bend * 0.5);
        let lean = vec3<f32>(cos(tile.origin.x), 0.0, sin(tile.origin.x));
        let middle = lean * (arc * 2.0 * half * half) + vec3<f32>(0.0, arc * sin(bend), 0.0);
        let bent = lean * cos(bend) - vec3<f32>(0.0, sin(bend), 0.0);
        let level = vec3<f32>(-lean.z, 0.0, lean.x);
        let angle = 6.2831853 * round;
        let outward = bent * cos(angle) + level * sin(angle);
        let far = tile.stem.z * (STEM_ROOT + (1.0 - STEM_ROOT) * along * along) + select(corner.y * height * globals.params.x, 0.0, line);
        p = globals.plant.xyz + middle + outward * far;
        // Lit from one side, and darker where the inside of the stem is seen through its end.
        lit = 0.8 + 0.2 * dot(outward, globals.light.xyz);
        if dot(outward, globals.eye.xyz - p) < 0.0 {
            lit *= 0.72;
        }
    } else if globals.helix.y > 4.5 {
        // The base of a plant: every corner lies on the sphere that it is a slice of, the
        // middle of its disc at the top. The same as `Plant::ground` of the layout.
        let ball = globals.helix.x;
        let on = select(corner.xz, corner.xy, line);
        let at = tile.lift.zw + (cell + on) * tile.cell;
        let far = min(dot(at, at), 4.0 * ball * ball);
        let part = far / (4.0 * ball * ball);
        let wide = sqrt(1.0 - part);
        let away = vec3<f32>(at.x * wide / ball, 1.0 - 2.0 * part, at.y * wide / ball);
        // Its columns are kept low and reach up to the sphere from inside it, so that none of
        // them hides where the stems start: the top of the sphere is the foot of the plant.
        let stands = select((corner.y * height - abs(height)) * globals.params.x * 0.25, 0.0, line);
        p = globals.plant.xyz + vec3<f32>(at.x * wide, -far / (2.0 * ball), at.y * wide) + away * stands;
        lit = 0.72 + 0.28 * clamp(dot(away, normalize(globals.light.xyz + vec3<f32>(0.0, 0.5, 0.0))), 0.0, 1.0);
    } else if line {
        // A line: an upright strip that faces the camera, as wide as its cell.
        let across = (corner.x - 0.5) * max(tile.cell.x, tile.cell.y);
        p.x = tile.origin.x + (cell.x + 0.5) * tile.cell.x + across * globals.params.y;
        p.z = tile.origin.y + (cell.y + 0.5) * tile.cell.y + across * globals.params.z;
    }
    // Tops are lit fully, the two pairs of sides less, so that columns read as solid.
    // They also darken towards the ground, which separates neighbours of one colour.
    let from_ground = select(corner.y, 1.0 - corner.y, height < 0.0);
    let side = (0.88 * abs(normal.x) + 0.74 * abs(normal.z)) * (0.78 + 0.22 * from_ground);
    // Both as strongly as the light is set to shade; not at all leaves the colours as they are.
    let strength = globals.light.w;
    let shade = max(1.0 + (abs(normal.y) + side - 1.0) * strength, 0.0) * max(1.0 + (lit - 1.0) * strength, 0.0);
    var out: Out;
    out.position = globals.view_proj * vec4<f32>(p, 1.0);
    out.colour = pow(colour.rgb * shade, vec3<f32>(2.2));
    return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.colour, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    cell: [f32; 2],
    height: f32,
    colour: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    params: [f32; 4],
    helix: [f32; 4],
    coil: [f32; 4],
    sphere: [f32; 4],
    up: [f32; 4],
    plant: [f32; 4],
    eye: [f32; 4],
    light: [f32; 4],
}

/// Bytes of what the shader is told about one tile.
const TILE_INFO: u64 = 48;

/// One box from (0, 0, 0) to (1, 1, 1): position and normal of the four corners of each face.
fn box_mesh() -> (Vec<[f32; 6]>, Vec<u16>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 1.0, 0.0], [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),
        ([0.0, -1.0, 0.0], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        ([1.0, 0.0, 0.0], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]]),
        ([-1.0, 0.0, 0.0], [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
        ([0.0, 0.0, 1.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),
        ([0.0, 0.0, -1.0], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, corners) in faces {
        let base = vertices.len() as u16;
        for c in corners {
            vertices.push([c[0], c[1], c[2], normal[0], normal[1], normal[2]]);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

type Mat4 = [f32; 16];

fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    out
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalised(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Where the camera stands and how it is turned. Everything is relative to the point on the
/// ground it looks at, which is the centre of the flat view.
#[derive(Clone, Copy)]
struct Eye {
    position: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
}

impl Eye {
    fn new(yaw: f32, pitch: f32, distance: f32) -> Self {
        let position = [distance * yaw.sin() * pitch.cos(), distance * pitch.sin(), distance * yaw.cos() * pitch.cos()];
        let forward = normalised([-position[0], -position[1], -position[2]]);
        let right = normalised(cross(forward, [0.0, 1.0, 0.0]));
        let up = cross(right, forward);
        Self { position, right, up, forward }
    }

    /// View and perspective projection in one matrix, column-major, with depth 0 to 1.
    fn view_proj(&self, aspect: f32, near: f32, far: f32) -> Mat4 {
        let (r, u, f, e) = (self.right, self.up, self.forward, self.position);
        let view: Mat4 = [
            r[0],
            u[0],
            -f[0],
            0.0, //
            r[1],
            u[1],
            -f[1],
            0.0, //
            r[2],
            u[2],
            -f[2],
            0.0, //
            -dot(r, e),
            -dot(u, e),
            dot(f, e),
            1.0,
        ];
        let t = 1.0 / (FOV / 2.0).tan();
        let proj: Mat4 = [
            t / aspect,
            0.0,
            0.0,
            0.0, //
            0.0,
            t,
            0.0,
            0.0, //
            0.0,
            0.0,
            far / (near - far),
            -1.0, //
            0.0,
            0.0,
            near * far / (near - far),
            0.0,
        ];
        mul(&proj, &view)
    }

    /// The point of the level plane `height` above the point looked at that lies under a
    /// screen position given as −1 … 1 across and up the view, and how far along the line of
    /// sight it is. `None` when the plane is not in front of the camera there.
    fn plane(&self, x: f32, y: f32, aspect: f32, height: f32) -> Option<(f32, f32, f32)> {
        let d = self.sight(x, y, aspect);
        let s = (height - self.position[1]) / d[1];
        (s.is_finite() && s > 0.0).then(|| (self.position[0] + d[0] * s, self.position[2] + d[2] * s, s))
    }

    /// The direction of the line of sight through a screen position given as −1 … 1 across and
    /// up the view. Its length is 1 along the direction the camera looks in.
    fn sight(&self, x: f32, y: f32, aspect: f32) -> [f32; 3] {
        let t = (FOV / 2.0).tan();
        std::array::from_fn(|i| self.forward[i] + self.right[i] * x * t * aspect + self.up[i] * y * t)
    }

    /// Whether any of a ball may be in view: one of `radius` around a point given relative to
    /// the point looked at, with nothing drawn further away than `far`.
    fn sees(&self, at: [f32; 3], radius: f32, aspect: f32, far: f32) -> bool {
        let from: [f32; 3] = std::array::from_fn(|i| at[i] - self.position[i]);
        let (x, y, z) = (dot(from, self.right), dot(from, self.up), dot(from, self.forward));
        let t = (FOV / 2.0).tan();
        z + radius > 0.0
            && z - radius < far
            && y.abs() <= z * t + radius * t.hypot(1.0)
            && x.abs() <= z * t * aspect + radius * (t * aspect).hypot(1.0)
    }
}

/// How far from the axis of a coiled ribbon the camera looks, when it is `distance` from that
/// point: at the axis from far away, so that all of the coil turns in place, and at the ribbon
/// itself from close by, so that zooming goes up to the weights and not through them. The same
/// for a sphere and its middle. `radius` is that of the coil or the sphere.
fn focus_of(radius: f64, distance: f64) -> f64 {
    radius * (1.0 - distance / (4.0 * radius)).clamp(0.0, 1.0)
}

/// The zoom at which all of a sphere is seen in a view of `vw` × `vh`.
fn sphere_fit(sphere: &Sphere, vw: f64, vh: f64) -> f64 {
    (vw.min(vh) * 0.76 / (2.0 * sphere.radius)).min(llm_microscope::camera::MAX_ZOOM)
}

/// The point of the layout whose weight a line of sight first meets on a sphere. The line
/// starts at `from` and runs along `along`; both are given across, up and along the ground,
/// from the middle of the sphere, as `Sphere::at` gives its points.
fn sphere_hit(sphere: &Sphere, from: [f64; 3], along: [f64; 3]) -> Option<(f64, f64)> {
    let inner = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (a, b) = (inner(along, along), 2.0 * inner(from, along));
    let c = inner(from, from) - sphere.radius * sphere.radius;
    let root = (b * b - 4.0 * a * c).sqrt();
    if a < 1e-18 || !root.is_finite() {
        return None;
    }
    // Where the line goes into the sphere, if that is ahead.
    let s = (-b - root) / (2.0 * a);
    (s > 0.0).then(|| sphere.flat(std::array::from_fn(|i| from[i] + along[i] * s)))
}

/// The point of the layout whose weight a line of sight first meets on a coiled ribbon: on the
/// outside of the near half or, through the space between the turns, on the inside of the far
/// half. The line starts at `from` and runs along `along`; both are given across, up and along
/// the ground, from the top of the axis of the cylinder. The ribbon starts on the side that
/// the last of the three points to, and from there goes round towards the first.
fn coil_hit(coil: &Coil, spacing: f64, from: [f64; 3], along: [f64; 3]) -> Option<(f64, f64)> {
    // Where the line goes into the cylinder and where it comes out of it.
    let a = along[0] * along[0] + along[2] * along[2];
    let b = 2.0 * (from[0] * along[0] + from[2] * along[2]);
    let c = from[0] * from[0] + from[2] * from[2] - coil.radius * coil.radius;
    let root = (b * b - 4.0 * a * c).sqrt();
    if a < 1e-18 || !root.is_finite() {
        return None;
    }
    [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)].into_iter().filter(|&s| s > 0.0).find_map(|s| {
        let at: [f64; 3] = std::array::from_fn(|i| from[i] + along[i] * s);
        let (far, across) = coil.at(at[0].atan2(at[2]), -at[1], spacing)?;
        Some(coil.flat(far, across))
    })
}

/// The point of the layout whose weight a line of sight first meets on a plant: on the outside
/// of one of its stems or, through the open end of one, on its inside, or on the base. The line
/// starts at `from` and runs along `along`; both are given across, up and along the ground,
/// from the middle of the base.
fn plant_hit(plant: &Plant, spacing: f64, from: [f64; 3], along: [f64; 3]) -> Option<(f64, f64)> {
    let inner = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let a = inner(along, along);
    if a < 1e-18 {
        return None;
    }
    let point = |s: f64| -> [f64; 3] { std::array::from_fn(|i| from[i] + along[i] * s) };
    // How far along the line the nearest weight met so far is, and where that is in the layout.
    let mut best: Option<(f64, (f64, f64))> = None;
    // The base: where the line goes into the sphere that it is a slice of, if that is above
    // its rim, or else, seen from below, where it comes out of it.
    let apart = [from[0], from[1] + plant.radius, from[2]];
    let (b, c) = (2.0 * inner(apart, along), inner(apart, apart) - plant.radius * plant.radius);
    let root = (b * b - 4.0 * a * c).sqrt();
    if root.is_finite() {
        best = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)].into_iter().filter(|&s| s > 0.0).find_map(|s| {
            let (x, y) = plant.flat(point(s))?;
            Some((s, (plant.cx + x, plant.cy + y)))
        });
    }
    for stem in plant.stems.iter().flatten() {
        // The part of the line inside a ball that holds all of the stem: one around the point
        // halfway between its two ends.
        let middle = stem.axis(1.0, spacing)[0].map(|p| p / 2.0);
        let radius = stem.long(spacing) / 2.0 + stem.width;
        let apart: [f64; 3] = std::array::from_fn(|i| from[i] - middle[i]);
        let (b, c) = (2.0 * inner(apart, along), inner(apart, apart) - radius * radius);
        let root = (b * b - 4.0 * a * c).sqrt();
        if !root.is_finite() {
            continue;
        }
        let (near, far) = (((-b - root) / (2.0 * a)).max(0.0), (-b + root) / (2.0 * a));
        if far <= near || best.is_some_and(|(s, _)| s <= near) {
            continue;
        }
        // How far outside the stem the line is, where it is beside the stem.
        let outside = |s: f64| stem.around(point(s), spacing).map(|(along, _, out)| out - stem.radius(along));
        let mut last: Option<(f64, f64)> = None;
        for i in 0..=SIGHT_STEPS {
            let s = near + (far - near) * i as f64 / SIGHT_STEPS as f64;
            let Some(out) = outside(s) else {
                last = None;
                continue;
            };
            if let Some((before, was)) = last
                && (was > 0.0) != (out > 0.0)
            {
                // Between these two steps the line goes through the stem: halve down to where.
                let (mut a, mut b) = (before, s);
                for _ in 0..40 {
                    let mid = (a + b) / 2.0;
                    match outside(mid) {
                        Some(m) if (m > 0.0) == (was > 0.0) => a = mid,
                        _ => b = mid,
                    }
                }
                if best.is_none_or(|(s, _)| a < s)
                    && let Some((along, angle, _)) = stem.around(point(a), spacing)
                {
                    let (x, y) = stem.flat(along, angle);
                    best = Some((a, (stem.cx + x, stem.cy + y)));
                }
                break;
            }
            last = Some((s, out));
        }
    }
    best.map(|(_, at)| at)
}

/// The height above its rim of a spiral that climbs, at a point of the layout: its own height
/// stretched by `spacing`, and level ground beyond the rim.
fn helix_ground(helix: &Helix, spacing: f64, x: f64, y: f64) -> f64 {
    helix.height(x, y).clamp(0.0, helix.top()) * spacing
}

/// Steps along a line of sight in which the place where it meets a spiral is looked for.
const SIGHT_STEPS: usize = 512;

/// The point of the layout where a line of sight first meets a spiral that climbs. The line
/// starts at `from` and runs along `along`; both are given as a place in the layout, the
/// height above the rim of the spiral, and the other coordinate of the layout.
fn helix_hit(helix: &Helix, spacing: f64, from: [f64; 3], along: [f64; 3]) -> Option<(f64, f64)> {
    // The part of the line that lies between the rim and the top, over the square of the spiral.
    let reach = helix.rings + 1.0;
    let slabs = [
        (from[0], along[0], helix.cx - reach, helix.cx + reach),
        (from[1], along[1], 0.0, helix.top() * spacing),
        (from[2], along[2], helix.cy - reach, helix.cy + reach),
    ];
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for (at, step, low, high) in slabs {
        if step.abs() < 1e-12 {
            if at < low || at > high {
                return None;
            }
            continue;
        }
        let (a, b) = ((low - at) / step, (high - at) / step);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    if !far.is_finite() || near >= far {
        return None;
    }
    let point = |s: f64| (from[0] + along[0] * s, from[1] + along[1] * s, from[2] + along[2] * s);
    // How far the line is above the spiral, where there is spiral below it.
    let above = |s: f64| {
        let (x, up, y) = point(s);
        helix.covers(x, y).then(|| up - helix_ground(helix, spacing, x, y))
    };
    let mut last: Option<(f64, f64)> = None;
    for i in 0..=SIGHT_STEPS {
        let s = near + (far - near) * i as f64 / SIGHT_STEPS as f64;
        let Some(over) = above(s) else {
            last = None;
            continue;
        };
        if let Some((before, was)) = last
            && (was > 0.0) != (over > 0.0)
        {
            // Between these two steps the line goes through the surface: halve down to where.
            let (mut a, mut b) = (before, s);
            for _ in 0..40 {
                let mid = (a + b) / 2.0;
                match above(mid) {
                    Some(m) if (m > 0.0) == (was > 0.0) => a = mid,
                    _ => b = mid,
                }
            }
            let (x, _, y) = point(b);
            return Some((x, y));
        }
        last = Some((s, over));
    }
    // A line that enters from the side comes in under the surface at the rim; one that ends
    // on the surface at the very last step is taken to meet it there.
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    tensor: u32,
    band: u16,
    display: Display,
    level: u8,
    tx: u32,
    ty: u32,
}

/// Identity of everything a tile's columns were made from; a change means making them again.
#[derive(Clone, Copy, PartialEq)]
struct Signature {
    tiles: [usize; 3],
    stats: usize,
    mapping_gen: u64,
    highlight: Option<Highlight>,
}

struct Columns {
    /// `None` when the tile has no columns in this band.
    buffer: Option<wgpu::Buffer>,
    count: u32,
    signature: Signature,
    preview: bool,
    last_used: u64,
}

struct Targets {
    size: [u32; 2],
    multisampled: wgpu::TextureView,
    resolved: wgpu::TextureView,
    depth: wgpu::TextureView,
}

struct Gpu {
    pipeline: wgpu::RenderPipeline,
    /// Draws every column as a thin upright strip instead of a box.
    line_pipeline: wgpu::RenderPipeline,
    line_vertices: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    globals: wgpu::Buffer,
    tiles: wgpu::Buffer,
    /// Bytes from one tile's entry in `tiles` to the next.
    tile_stride: u32,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    targets: Option<Targets>,
    texture: Option<egui::TextureId>,
}

/// State of the 3D view.
pub struct Scene {
    /// Turn around the vertical axis and height of the camera above the ground, in radians.
    /// Around a sphere the camera may also be below its equator.
    yaw: f32,
    pitch: f32,
    /// How high above the lowest tensor the camera looks, where the tensors are stacked, or
    /// above the rim of a spiral that climbs, or above the foot of a coiled ribbon.
    height: f64,
    gpu: Option<Gpu>,
    columns: HashMap<Key, Columns>,
    frame: u64,
}

impl Default for Scene {
    fn default() -> Self {
        Self { yaw: 0.5, pitch: 0.75, height: 0.0, gpu: None, columns: HashMap::new(), frame: 0 }
    }
}

impl Gpu {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::util::DeviceExt;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("columns"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let tile_stride = device.limits().min_uniform_buffer_offset_alignment.max(TILE_INFO as u32);
        let uniform = |dynamic: bool, size: u64| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: std::num::NonZeroU64::new(size),
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("columns"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: uniform(false, size_of::<Globals>() as u64),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: uniform(true, TILE_INFO),
                    count: None,
                },
            ],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("columns globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("columns tiles"),
            size: tile_stride as u64 * MAX_DRAWS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("columns"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &tiles,
                        offset: 0,
                        size: std::num::NonZeroU64::new(TILE_INFO),
                    }),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("columns"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("columns"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: 24,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Instance>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![2 => Float32x2, 3 => Float32, 4 => Unorm8x4],
                        }),
                    ],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState { topology, ..wgpu::PrimitiveState::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState { count: SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOUR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make(wgpu::PrimitiveTopology::TriangleList);
        let line_pipeline = make(wgpu::PrimitiveTopology::TriangleStrip);
        // A line is an upright strip, lit like the top of a column; the shader turns it to the camera.
        let line: [[f32; 6]; 4] = [
            [0.0, 0.0, 0.5, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.5, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.5, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.5, 0.0, 1.0, 0.0],
        ];
        let line_vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("column line"),
            contents: bytemuck::cast_slice(&line),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let (vertices, indices) = box_mesh();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("column box"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("column box indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            pipeline,
            line_pipeline,
            line_vertices,
            bind_group,
            globals,
            tiles,
            tile_stride,
            vertices: vertex_buffer,
            indices: index_buffer,
            index_count: indices.len() as u32,
            targets: None,
            texture: None,
        }
    }

    /// Makes the pictures drawn into match the canvas, and tells egui about the result.
    fn resize(&mut self, state: &egui_wgpu::RenderState, size: [u32; 2]) -> egui::TextureId {
        if let (Some(t), Some(id)) = (&self.targets, self.texture)
            && t.size == size
        {
            return id;
        }
        let texture = |label, format, samples, usage| {
            state
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let targets = Targets {
            size,
            multisampled: texture("columns multisampled", COLOUR_FORMAT, SAMPLES, attachment),
            resolved: texture("columns", COLOUR_FORMAT, 1, attachment | wgpu::TextureUsages::TEXTURE_BINDING),
            depth: texture("columns depth", DEPTH_FORMAT, SAMPLES, attachment),
        };
        let mut renderer = state.renderer.write();
        let id = match self.texture {
            Some(id) => {
                renderer.update_egui_texture_from_wgpu_texture(
                    &state.device,
                    &targets.resolved,
                    wgpu::FilterMode::Linear,
                    id,
                );
                id
            }
            None => renderer.register_native_texture(&state.device, &targets.resolved, wgpu::FilterMode::Linear),
        };
        self.targets = Some(targets);
        self.texture = Some(id);
        id
    }
}

/// The columns of one tile: where each stands in the tile, its height and its colour.
/// Only rows `rows` of the tile's own texel rows belong to the band being drawn.
fn instances(
    mapping: &Mapping,
    stats: &TensorStats,
    tiles: &[Arc<Tile>],
    rows: std::ops::Range<u32>,
    highlight: Option<Highlight>,
) -> Vec<Instance> {
    let first = &tiles[0];
    let norm = mapping.norm(stats, first.level, first.preview);
    let mut colours = if tiles.len() == 3 {
        mapping.render_rgb(norm, [&tiles[0], &tiles[1], &tiles[2]])
    } else {
        mapping.render(norm, first)
    };
    if let Some(h) = highlight {
        let shown: Vec<&Tile> = tiles.iter().map(|t| t.as_ref()).collect();
        h.paint(&mut colours, &shown);
    }
    let mut heights = mapping.heights(norm, first);
    if tiles.len() == 3 && tiles[1..].iter().all(|t| (t.w, t.h) == (first.w, first.h)) {
        for other in &tiles[1..] {
            for (h, o) in heights.iter_mut().zip(mapping.heights(norm, other)) {
                *h += o;
            }
        }
        heights.iter_mut().for_each(|h| *h /= 3.0);
    }
    let mut out = Vec::with_capacity((first.w * (rows.end - rows.start)) as usize);
    for y in rows {
        for x in 0..first.w {
            let i = (y * first.w + x) as usize;
            let c = &colours[i * 4..i * 4 + 4];
            if c[3] == 0 {
                continue;
            }
            out.push(Instance { cell: [x as f32, y as f32], height: heights[i], colour: [c[0], c[1], c[2], 255] });
        }
    }
    out
}

impl Scene {
    /// The angle the view is turned to around the upright axis, in radians.
    pub fn yaw(&self) -> f32 {
        self.yaw
    }

    pub fn set_yaw(&mut self, yaw: f32) {
        self.yaw = yaw;
    }

    pub fn clear(&mut self) {
        self.columns.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        state: Option<&egui_wgpu::RenderState>,
        canvas: &mut Canvas,
        doc: &Doc,
        mapping: &Mapping,
        mapping_gen: u64,
        settings: &ViewSettings,
        selected: &mut Option<u32>,
    ) {
        self.frame += 1;
        let rect = ui.available_rect_before_wrap();
        canvas.rect = rect;
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        settings.background.paint(&painter, rect);
        let Some(state) = state else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "The 3D view needs the wgpu renderer",
                FontId::proportional(14.0),
                Color32::from_gray(180),
            );
            return;
        };
        let (vw, vh) = (rect.width() as f64, rect.height() as f64);
        if vw < 2.0 || vh < 2.0 {
            return;
        }
        // Stacked tensors float at their own heights and a spiral may climb; everywhere else
        // all weights lie on the ground.
        let stacked = doc.layout.stacked();
        let helix = doc.layout.helix;
        let coil = doc.layout.coil;
        let sphere = doc.layout.sphere;
        let plant = doc.layout.plant.as_ref();
        let spacing = if doc.layout.only_3d() { settings.spacing.max(0.01) as f64 } else { 1.0 };
        // How far from the middle of its base a plant reaches, and how high.
        let grown = plant.map(|p| p.reach(spacing));
        let tower = match (&coil, &sphere, &grown) {
            (Some(c), _, _) => c.height(spacing),
            (_, Some(s), _) => 2.0 * s.radius,
            (_, _, Some((_, high))) => *high,
            _ => helix.map_or(doc.layout.top(), |h| h.top()) * spacing,
        };
        canvas.tall = grown.map_or(tower, |(wide, high)| high.max(2.0 * wide));
        if let Some(c) = &coil {
            let b = doc.layout.bounds;
            let middle = (b.x + b.w / 2.0, b.y + b.h / 2.0);
            if let Some(r) = canvas.fit_tensor.take().and_then(|t| doc.layout.rect(t)) {
                // The middle of the tensor, from the side it is on.
                canvas.fit_all = false;
                (canvas.camera.cx, canvas.camera.cy) = middle;
                let (along, across) = c.ribbon(r.x + r.w / 2.0, r.y + r.h / 2.0);
                self.yaw = (along / c.radius).rem_euclid(std::f64::consts::TAU) as f32;
                self.height = tower - c.drop(along, spacing) - across;
                canvas.camera.zoom = (vh * 0.5 / r.h.min(c.band))
                    .min(vw * 0.8 / r.w.min(c.radius))
                    .min(llm_microscope::camera::MAX_ZOOM);
            } else if canvas.fit_all {
                // All of it, seen from the side and a little from above.
                canvas.fit_all = false;
                (canvas.camera.cx, canvas.camera.cy) = middle;
                (self.yaw, self.pitch) = (0.6, 0.3);
                let seen = tower * (self.pitch.cos() as f64) + 2.0 * c.radius * (self.pitch.sin() as f64);
                canvas.camera.zoom =
                    (vh * 0.76 / seen).min(vw * 0.8 / (2.0 * c.radius)).min(llm_microscope::camera::MAX_ZOOM);
                self.height = tower / 2.0;
            }
            // The flat camera stays where it is: moving it, as the keys do, moves round the
            // coil and up and down it instead.
            self.yaw += ((canvas.camera.cx - middle.0) / c.radius) as f32;
            self.height -= canvas.camera.cy - middle.1;
            (canvas.camera.cx, canvas.camera.cy) = middle;
        } else if let Some(s) = &sphere {
            let b = doc.layout.bounds;
            let middle = (b.x + b.w / 2.0, b.y + b.h / 2.0);
            if let Some(r) = canvas.fit_tensor.take().and_then(|t| doc.layout.rect(t)) {
                // A tensor is a band around the sphere: seen from above its middle, on the
                // side that faced the camera already.
                canvas.fit_all = false;
                (canvas.camera.cx, canvas.camera.cy) = middle;
                let level = |y: f64| (1.0 - 2.0 * s.down(y)).asin();
                let (top, bottom) = (level(r.y), level(r.bottom()));
                self.pitch = ((top + bottom) / 2.0) as f32;
                canvas.camera.zoom = (vh * 0.5 / (s.radius * (top - bottom)).max(1.0))
                    .clamp(sphere_fit(s, vw, vh), llm_microscope::camera::MAX_ZOOM);
            } else if canvas.fit_all {
                // All of it, with the top pole tilted a little towards the camera.
                canvas.fit_all = false;
                (canvas.camera.cx, canvas.camera.cy) = middle;
                (self.yaw, self.pitch) = (0.6, 0.35);
                canvas.camera.zoom = sphere_fit(s, vw, vh);
            }
            // The flat camera stays where it is: moving it, as the keys do, turns the sphere.
            self.yaw += ((canvas.camera.cx - middle.0) / s.radius) as f32;
            self.pitch -= ((canvas.camera.cy - middle.1) / s.radius) as f32;
            (canvas.camera.cx, canvas.camera.cy) = middle;
            self.height = 0.0;
        } else if let Some(h) = &helix {
            if canvas.fit_all {
                // All of it, seen from above at an angle that shows the climb.
                canvas.fit_all = false;
                (self.yaw, self.pitch) = (0.6, 0.45);
                let (sin, cos) = (self.pitch.sin() as f64, self.pitch.cos() as f64);
                let towards = (self.yaw.sin() as f64, self.yaw.cos() as f64);
                let side = doc.layout.bounds.w.max(1.0);
                // How much ground it covers towards the camera, and how tall it then looks.
                let deep = if h.round { side } else { side * (towards.0.abs() + towards.1.abs()) };
                let (low, high) = (-deep / 2.0 * sin, (tower * cos).max(deep / 2.0 * sin));
                // The camera looks at the spiral itself: at the place on the side that faces
                // it which is seen halfway up the picture.
                let seen = |far: f64| {
                    helix_ground(h, spacing, h.cx + towards.0 * far, h.cy + towards.1 * far) * cos - far * sin
                };
                let (mut a, mut b) = (0.0, deep);
                for _ in 0..40 {
                    let mid = (a + b) / 2.0;
                    if seen(mid) > (low + high) / 2.0 { a = mid } else { b = mid }
                }
                canvas.camera.cx = h.cx + towards.0 * a;
                canvas.camera.cy = h.cy + towards.1 * a;
                canvas.camera.zoom =
                    (vh * 0.78 / (high - low)).min(vw * 0.8 / (deep * 1.1)).min(llm_microscope::camera::MAX_ZOOM);
            }
        } else if let (Some(p), Some((wide, high))) = (plant, grown) {
            if canvas.fit_all {
                // All of it, seen from the side and a little from above.
                canvas.fit_all = false;
                (self.yaw, self.pitch) = (0.6, 0.3);
                (canvas.camera.cx, canvas.camera.cy) = (p.cx, p.cy);
                let tall = high + p.depth();
                let seen = tall * (self.pitch.cos() as f64) + 2.0 * wide * (self.pitch.sin() as f64);
                canvas.camera.zoom = (vh * 0.8 / seen.max(1.0))
                    .min(vw * 0.86 / (2.0 * wide).max(1.0))
                    .min(llm_microscope::camera::MAX_ZOOM);
                self.height = tall * 0.45 - p.depth();
            }
            // The weights of a stem have no place on the ground to go to.
            canvas.fit_tensor = None;
        } else if !stacked {
            self.height = 0.0;
        } else if let Some(t) = canvas.fit_tensor {
            self.height = doc.layout.lift_of(t) * spacing;
        } else if canvas.fit_all {
            // The whole stack, seen from the side and a little from above.
            canvas.fit_all = false;
            (self.yaw, self.pitch) = (0.6, 0.3);
            let b = doc.layout.bounds;
            let seen = tower * (self.pitch.cos() as f64) + b.w.max(b.h) * (self.pitch.sin() as f64);
            canvas.camera.cx = b.x + b.w / 2.0;
            canvas.camera.cy = b.y + b.h / 2.0;
            canvas.camera.zoom =
                (vh * 0.7 / seen.max(1.0)).min(vw * 0.8 / b.w.max(b.h).max(1.0)).min(llm_microscope::camera::MAX_ZOOM);
            self.height = tower / 2.0;
        }
        let one = stacked && canvas.fit_tensor.is_some();
        canvas.apply_fit(doc, vw, vh);
        if one {
            // Further back than on the ground, to see the tensor among its neighbours.
            canvas.camera.zoom *= 0.45;
        }

        // ---- input -------------------------------------------------------------------------
        let (shift, scroll, pinch) = ui.input(|i| (i.modifiers.shift, i.smooth_scroll_delta(), i.zoom_delta()));
        let pan = response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
            || (shift && response.dragged_by(egui::PointerButton::Primary));
        let d = response.drag_delta();
        if let Some(s) = &sphere {
            // Every drag turns the sphere. From close by its surface follows the pointer.
            if pan || response.dragged_by(egui::PointerButton::Primary) {
                let rate = (1.0 / (canvas.camera.zoom * s.radius)).min(0.007) as f32;
                self.yaw -= d.x * rate;
                self.pitch += d.y * rate;
            }
        } else if pan {
            // Along the ground: sideways as on screen, and towards or away from the camera.
            let (sin, cos) = (self.yaw.sin() as f64, self.yaw.cos() as f64);
            let (dx, dy) = (d.x as f64 / canvas.camera.zoom, d.y as f64 / canvas.camera.zoom);
            if let Some(c) = &coil {
                // Round the coil, and up and down it.
                self.yaw -= (dx / c.radius) as f32;
                self.height += dy / (self.pitch.cos() as f64).max(0.35);
            } else if stacked || plant.is_some() {
                // Sideways as on screen, and up and down the stack or the plant.
                canvas.camera.cx -= cos * dx;
                canvas.camera.cy -= -sin * dx;
                let reach = tower * 0.1 + doc.layout.lift_step;
                self.height = (self.height + dy / (self.pitch.cos() as f64).max(0.35)).clamp(-reach, tower + reach);
            } else {
                let depth = dy / (self.pitch.sin() as f64).max(0.35);
                canvas.camera.cx -= cos * dx + sin * depth;
                canvas.camera.cy -= -sin * dx + cos * depth;
            }
        } else if response.dragged_by(egui::PointerButton::Primary) {
            self.yaw -= d.x * 0.007;
            self.pitch = (self.pitch + d.y * 0.007).clamp(0.08, 1.55);
        }
        if response.hovered() {
            let factor = pinch as f64 * (scroll.y as f64 * 0.0045).exp();
            if factor != 1.0 {
                let min = canvas.min_zoom(doc);
                canvas.camera.zoom_at(0.0, 0.0, factor, min);
            }
        }

        if let Some(h) = &helix {
            // The camera looks at the spiral where it is, so that zooming goes towards it.
            self.height = helix_ground(h, spacing, canvas.camera.cx, canvas.camera.cy);
        }
        if coil.is_some() || sphere.is_some() {
            // Kept small, so that the angle stays exact however often the coil is turned.
            self.yaw = (self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            self.height = self.height.clamp(-0.1 * tower, 1.1 * tower);
        }
        // Only a sphere is also seen from below, and either of its poles from almost above it.
        self.pitch = if sphere.is_some() { self.pitch.clamp(-1.5, 1.5) } else { self.pitch.clamp(0.08, 1.55) };
        let height = self.height;
        let zoom = canvas.camera.zoom;
        let aspect = (vw / vh) as f32;
        // At this distance the ground at the centre is as large as in the flat view.
        let distance = (vh / zoom / 2.0) as f32 / (FOV / 2.0).tan();
        let eye = Eye::new(self.yaw, self.pitch, distance);
        // A coiled ribbon is drawn around the point looked at: how far that is from the axis of
        // the cylinder, towards the camera, and how far below the top of the coil.
        // A sphere likewise: how far that point is from its middle, towards the camera.
        let focus = match (&coil, &sphere) {
            (Some(c), _) => focus_of(c.radius, distance as f64),
            (_, Some(s)) => focus_of(s.radius, distance as f64),
            _ => 0.0,
        };
        let sunk = tower - height;
        let (yaw_sin, yaw_cos) = ((self.yaw as f64).sin(), (self.yaw as f64).cos());
        let (pitch_sin, pitch_cos) = ((self.pitch as f64).sin(), (self.pitch as f64).cos());
        // The direction from the point looked at to the camera.
        let towards = [yaw_sin * pitch_cos, pitch_sin, yaw_cos * pitch_cos];

        // ---- pointer -----------------------------------------------------------------------
        canvas.hover = None;
        if let Some(p) = response.hover_pos() {
            let x = (p.x - rect.center().x) / (rect.width() / 2.0);
            let y = (rect.center().y - p.y) / (rect.height() / 2.0);
            let (cx, cy) = (canvas.camera.cx, canvas.camera.cy);
            if stacked {
                // The nearest tensor that the line of sight goes through.
                let mut nearest: Option<(f32, u32, f64, f64)> = None;
                for (t, r) in doc.layout.rects.iter().enumerate().filter_map(|(t, r)| Some((t as u32, (*r)?))) {
                    let up = (doc.layout.lift_of(t) * spacing - height) as f32;
                    let Some((gx, gz, far)) = eye.plane(x, y, aspect, up) else { continue };
                    let (wx, wz) = (cx + gx as f64, cy + gz as f64);
                    if r.contains(wx, wz) && nearest.is_none_or(|n| far < n.0) {
                        nearest = Some((far, t, wx, wz));
                    }
                }
                canvas.hover = nearest
                    .and_then(|(_, t, wx, wz)| doc.layout.hit_in(t, wx, wz))
                    .and_then(|(t, row, col)| canvas.hover_of(doc, mapping, t, row, col));
            } else if let Some(c) = &coil {
                let from = [
                    focus * yaw_sin + eye.position[0] as f64,
                    eye.position[1] as f64 - sunk,
                    focus * yaw_cos + eye.position[2] as f64,
                ];
                canvas.hover = coil_hit(c, spacing, from, eye.sight(x, y, aspect).map(f64::from))
                    .and_then(|(wx, wz)| canvas.hover_at(doc, mapping, wx, wz));
            } else if let Some(s) = &sphere {
                let from = towards.map(|t| t * (focus + distance as f64));
                canvas.hover = sphere_hit(s, from, eye.sight(x, y, aspect).map(f64::from))
                    .and_then(|(wx, wz)| canvas.hover_at(doc, mapping, wx, wz));
            } else if let Some(p) = plant {
                let from = [
                    cx - p.cx + eye.position[0] as f64,
                    height + eye.position[1] as f64,
                    cy - p.cy + eye.position[2] as f64,
                ];
                canvas.hover = plant_hit(p, spacing, from, eye.sight(x, y, aspect).map(f64::from))
                    .and_then(|(wx, wz)| canvas.hover_at(doc, mapping, wx, wz));
            } else if let Some(h) = &helix {
                let from = [cx + eye.position[0] as f64, height + eye.position[1] as f64, cy + eye.position[2] as f64];
                canvas.hover = helix_hit(h, spacing, from, eye.sight(x, y, aspect).map(f64::from))
                    .and_then(|(wx, wz)| canvas.hover_at(doc, mapping, wx, wz));
            } else if let Some((gx, gz, _)) = eye.plane(x, y, aspect, 0.0) {
                canvas.hover = canvas.hover_at(doc, mapping, cx + gx as f64, cy + gz as f64);
            }
        }
        if response.clicked() {
            *selected = canvas.hover.as_ref().map(|h| h.tensor).filter(|&t| t < WHOLE);
        }
        if response.double_clicked() {
            match canvas.hover.as_ref() {
                Some(h) => canvas.fit_tensor = Some(h.tensor),
                None => canvas.fit_all = true,
            }
            ui.ctx().request_repaint();
        }

        // ---- tiles -------------------------------------------------------------------------
        let gpu = self.gpu.get_or_insert_with(|| Gpu::new(&state.device));
        let ppp = ui.ctx().pixels_per_point();
        let size = [((rect.width() * ppp).round() as u32).max(1), ((rect.height() * ppp).round() as u32).max(1)];
        let texture = gpu.resize(state, size);

        let flat = canvas.camera.visible(vw, vh);
        let reach = llm_microscope::layout::Rect64 {
            x: canvas.camera.cx - flat.w * REACH / 2.0,
            y: canvas.camera.cy - flat.h * REACH / 2.0,
            w: flat.w * REACH,
            h: flat.h * REACH,
        };
        // What of a coiled ribbon is in view is found tile by tile, on the cylinder, and what
        // of a sphere and of a plant likewise.
        let reach = if coil.is_some() || sphere.is_some() || plant.is_some() { doc.layout.bounds } else { reach };
        let reach_far = distance * (1.0 + REACH as f32 * 3.0);
        // How far a column of height 1 stands out from a coiled ribbon: a part of what is in
        // view, as on the ground, but never so far that the turns are hidden.
        // From a sphere likewise, as a part of its radius, and from the stems of a plant as a
        // part of how thick the thinnest of them is.
        let relief = settings.column_height as f64
            * match (&coil, &sphere, plant) {
                (Some(c), _, _) => (c.band * COIL_RELIEF).min(vh / zoom * 0.05),
                (_, Some(s), _) => (s.radius * SPHERE_RELIEF).min(vh / zoom * 0.03),
                (_, _, Some(p)) => {
                    let thin = p.stems.iter().flatten().map(|s| s.width).fold(p.radius, f64::min);
                    (thin * STEM_RELIEF).min(vh / zoom * 0.03)
                }
                _ => 0.0,
            };
        // Whether any of a stretch of a coiled ribbon may be in view: one that starts `along`
        // and `across` the ribbon and is `long` and `wide`. And the angle around the cylinder
        // at which it starts, counted from the camera, and how high its upper edge is there
        // above the point looked at.
        let yaw = self.yaw as f64;
        let on_coil = |c: &Coil, along: f64, across: f64, long: f64, wide: f64| {
            let turn = |along: f64| {
                let angle = along / c.radius - yaw;
                (angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
            };
            let rise = |along: f64| sunk - c.drop(along, spacing);
            // No point of a stretch is further from its middle than half of it is long.
            let angle = turn(along + long / 2.0);
            let (sideways, towards) = (c.radius * angle.sin(), c.radius * angle.cos() - focus);
            let middle = [
                (sideways * yaw_cos + towards * yaw_sin) as f32,
                (rise(along + long / 2.0) - across - wide / 2.0) as f32,
                (towards * yaw_cos - sideways * yaw_sin) as f32,
            ];
            let radius = (long / 2.0).hypot(wide / 2.0 + c.drop(long / 2.0, spacing)) + relief.abs();
            (eye.sees(middle, radius as f32, aspect, reach_far), turn(along), rise(along))
        };
        // Whether any of a part of a sphere may be in view: the part that a rectangle of the
        // layout covers, which is `w` wide and `h` tall and starts at `x` and `y`.
        let on_sphere = |s: &Sphere, x: f64, y: f64, w: f64, h: f64| {
            // The angles above the equator of its upper and lower edge, and how far along the
            // surface, as an angle, any of it is from its middle at most.
            let (top, bottom) = ((1.0 - 2.0 * s.down(y)).asin(), (1.0 - 2.0 * s.down(y + h)).asin());
            let widest = if top * bottom <= 0.0 { 1.0 } else { top.cos().max(bottom.cos()) };
            let spread = (top - bottom) / 2.0 + widest * std::f64::consts::PI * (w / s.width).min(1.0);
            let spread = spread.min(std::f64::consts::PI);
            let (level, angle) = ((top + bottom) / 2.0, s.around(x + w / 2.0));
            let middle = [level.cos() * angle.sin(), level.sin(), level.cos() * angle.cos()];
            // Not all of it beyond the horizon, where the sphere itself hides it.
            let away = (0..3).map(|i| middle[i] * towards[i]).sum::<f64>().clamp(-1.0, 1.0).acos();
            let horizon =
                (s.radius / (focus + distance as f64)).min(1.0).acos() + (s.radius / (s.radius + relief.abs())).acos();
            let at: [f32; 3] = std::array::from_fn(|i| (s.radius * middle[i] - focus * towards[i]) as f32);
            let radius = 2.0 * s.radius * (spread / 2.0).sin() + relief.abs();
            away - spread <= horizon && eye.sees(at, radius as f32, aspect, reach_far)
        };
        // Where the middle of the base of a plant is, from the point looked at, and whether any
        // of a ball around a point given from there may be in view.
        let rooted = plant.map_or([0.0; 3], |p| [p.cx - canvas.camera.cx, -height, p.cy - canvas.camera.cy]);
        let in_view = |at: [f64; 3], radius: f64| {
            eye.sees(std::array::from_fn(|i| (rooted[i] + at[i]) as f32), radius as f32, aspect, reach_far)
        };
        // Whether any of a part of a stem may be in view: the part that a rectangle of its disc
        // is wound into, which is `w` wide and `h` tall and starts at `x` and `y` from the
        // middle of the disc.
        let on_stem = |s: &Stem, x: f64, y: f64, w: f64, h: f64| {
            let nearest = 0f64.clamp(x, x + w).hypot(0f64.clamp(y, y + h));
            let furthest = x.abs().max((x + w).abs()).hypot(y.abs().max((y + h).abs()));
            // What one turn more or less moves a weight along the stem here.
            let turn = s.long(spacing) * (s.along(nearest + 1.0) - s.along(nearest));
            if nearest < w.hypot(h) {
                // It goes round the stem: all of the stem between its first ring and its last.
                let (first, last) = (s.along(nearest), s.along(furthest + 1.0));
                let (a, b) = (s.axis(first, spacing)[0], s.axis(last, spacing)[0]);
                let radius = s.long(spacing) * (last - first) / 2.0 + s.radius(last) + relief.abs();
                return in_view(std::array::from_fn(|i| (a[i] + b[i]) / 2.0), radius);
            }
            // A patch on one side of the stem: what lies between its corners.
            let mid = (x + w / 2.0, y + h / 2.0);
            let middle = s.at(mid.0, mid.1, mid, 0.0, spacing);
            let radius = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
                .into_iter()
                .map(|(cx, cy)| {
                    let corner = s.at(cx, cy, mid, 0.0, spacing);
                    (0..3).map(|i| (corner[i] - middle[i]).powi(2)).sum::<f64>().sqrt()
                })
                .fold(0.0, f64::max);
            in_view(middle, radius * 1.25 + turn + relief.abs())
        };
        let rgb = mapping.colormap == Colormap::Rgb;
        let mut wanted: Vec<(f32, TileKey)> = Vec::new();
        let mut wanted_views: Vec<View> = Vec::new();
        let mut budget = BUILDS_PER_FRAME;
        let mut info = FrameInfo::default();
        // Per tile drawn: where it is and which columns.
        let mut draws: Vec<([f32; 12], Key)> = Vec::new();
        // Tensors of the stack further than this above or below the point looked at are left out.
        let storeys = flat.h * REACH * 1.5 / (self.pitch.cos() as f64).max(0.3);
        let mut named: Vec<u32> = Vec::new();
        let mut sorting = false;

        for (index, group) in doc.layout.groups.iter().enumerate() {
            if !group.rect.intersects(&reach) {
                continue;
            }
            // The stem that the disc of the group is wound around, in a plant.
            let stem = plant.and_then(|p| p.stem(index));
            for &tensor in &group.tensors {
                let Some(wr) = doc.layout.rect(tensor) else { continue };
                if !wr.intersects(&reach) {
                    continue;
                }
                // The middle of a spiral that climbs is its top.
                let up = if helix.is_some() { tower } else { doc.layout.lift_of(tensor) * spacing } - height;
                if stacked && up.abs() > storeys {
                    continue;
                }
                let meta = doc.model.tensors.get(tensor as usize);
                if coil.is_none() && sphere.is_none() && plant.is_none() {
                    named.push(tensor);
                }
                if let Some(meta) = meta {
                    if !meta.drawable() {
                        continue;
                    }
                    if mapping.display == Display::Contribution && activation(doc, tensor).is_none() {
                        continue;
                    }
                    if mapping.display == Display::Diff
                        && let Some(Err(_)) = doc.store.reference().map(|r| r.pairs[tensor as usize])
                    {
                        continue;
                    }
                }
                let (views, nviews) = views_for(mapping.display, rgb, tensor, doc);
                let views = &views[..nviews];
                // `ready` is false while all weights are still being put in order.
                let Some((geom, ready)) = doc.geom(views[0]) else {
                    info.missing_tiles += 1;
                    sorting = true;
                    continue;
                };
                if geom.is_empty() {
                    continue;
                }
                if !ready {
                    info.missing_tiles += 1;
                }
                let highlight = canvas.highlight.filter(|h| h.tensor == tensor);
                let stats: Option<Arc<TensorStats>> = match mapping.scope {
                    _ if !ready => None,
                    Scope::Model if meta.is_some() => doc.pooled_stats(views[0].mode),
                    _ => doc.store.stats(views[0]),
                };
                // The level whose columns are COLUMN_PX to twice that wide at the centre.
                let wide = match (coil, sphere) {
                    _ if settings.lines => LINE_PX,
                    (None, None) if plant.is_none() => COLUMN_PX,
                    _ => COIL_PX,
                };
                let level = ((wide / zoom / geom.stride as f64).log2().ceil().max(0.0) as u8).min(geom.max_level());
                if level >= STORED_LEVEL {
                    wanted_views.extend_from_slice(views);
                }
                let texel_w = (geom.stride << level) as f64;
                let texel_h = (1u64 << level) as f64;
                let tile_w = texel_w * TILE as f64;
                let tile_h = texel_h * TILE as f64;
                let (nx, ny) = geom.tiles(level);
                for (band_index, band) in doc.layout.bands_of(tensor).iter().enumerate() {
                    let wr = band.rect;
                    if !wr.intersects(&reach) {
                        continue;
                    }
                    let origin_y = wr.y - band.row0 as f64;
                    // The stretch of a coiled ribbon that the band lies on: where it starts
                    // along the ribbon, and how far across the ribbon the band starts.
                    let stretch = coil.map(|c| c.ribbon(wr.x, wr.y));
                    if let (Some(c), Some((along, across))) = (&coil, stretch)
                        && !on_coil(c, along, across, wr.w, wr.h).0
                    {
                        continue;
                    }
                    if let Some(s) = &sphere
                        && !on_sphere(s, wr.x, wr.y, wr.w, wr.h)
                    {
                        continue;
                    }
                    let top = reach.y.max(wr.y) - origin_y;
                    let bottom = reach.bottom().min(wr.bottom()) - origin_y;
                    let tx0 = (((reach.x - wr.x) / tile_w).floor().max(0.0) as u32).min(nx.saturating_sub(1));
                    let ty0 = ((top / tile_h).floor().max(0.0) as u32).min(ny.saturating_sub(1));
                    let tx1 = (((reach.right() - wr.x) / tile_w).ceil().max(1.0) as u32).min(nx);
                    let ty1 = ((bottom / tile_h).ceil().max(1.0) as u32).min(ny);
                    for ty in ty0..ty1 {
                        for tx in tx0..tx1 {
                            let Some((_, h)) = geom.tile_size(level, tx, ty) else { continue };
                            // Texel rows of this tile that lie in the band.
                            let first_row = ty as u64 * TILE as u64;
                            let lo = (band.row0 >> level).saturating_sub(first_row).min(h as u64) as u32;
                            let hi = ((band.row0 + band.rows).div_ceil(1 << level))
                                .saturating_sub(first_row)
                                .min(h as u64) as u32;
                            if lo >= hi {
                                continue;
                            }
                            // Where the tile is on a coiled ribbon, if any of it is in view.
                            let mut coiled = None;
                            if let (Some(c), Some((along, across))) = (&coil, stretch) {
                                let (left, long) = (tx as f64 * tile_w, tile_w.min(wr.w - tx as f64 * tile_w));
                                let start = across + origin_y + ty as f64 * tile_h - wr.y;
                                let (first, last) = (start + lo as f64 * texel_h, start + hi as f64 * texel_h);
                                let (first, last) = (first.max(across), last.min(across + wr.h));
                                let (seen, angle, rise) = on_coil(c, along + left, first, long, last - first);
                                if !seen {
                                    continue;
                                }
                                coiled = Some([
                                    angle as f32,
                                    rise as f32,
                                    texel_w as f32,
                                    texel_h as f32,
                                    start as f32,
                                    long as f32,
                                    across as f32,
                                    (across + wr.h) as f32,
                                ]);
                            }
                            // Where the tile is on a sphere, if any of it is in view.
                            if let Some(s) = &sphere {
                                let (left, long) = (tx as f64 * tile_w, tile_w.min(wr.w - tx as f64 * tile_w));
                                let start = origin_y + ty as f64 * tile_h;
                                let first = start + lo as f64 * texel_h;
                                let last = (start + hi as f64 * texel_h).min(wr.bottom());
                                if !on_sphere(s, wr.x + left, first, long, last - first) {
                                    continue;
                                }
                                let angle = s.around(wr.x + left) - yaw;
                                let angle = (angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                                    - std::f64::consts::PI;
                                let down = start / s.rows;
                                coiled = Some([
                                    angle as f32,
                                    (down - (1.0 - pitch_sin) / 2.0) as f32,
                                    s.around(texel_w) as f32,
                                    (texel_h / s.rows) as f32,
                                    down as f32,
                                    (1.0 - down) as f32,
                                    s.around(long) as f32,
                                    ((wr.bottom() - start) / s.rows) as f32,
                                ]);
                            }
                            // Where the tile is on a plant, if any of it is in view: wound
                            // around its stem, or on the ground in the base.
                            if let Some(p) = plant {
                                let (left, top) = (wr.x + tx as f64 * tile_w, origin_y + ty as f64 * tile_h);
                                let (w, h) = (tile_w.min(wr.right() - left), tile_h.min(wr.bottom() - top));
                                let seen = match stem {
                                    Some(s) => on_stem(s, left - s.cx, top - s.cy, w, h),
                                    None => in_view(
                                        p.ground(left + w / 2.0 - p.cx, top + h / 2.0 - p.cy, 0.0),
                                        w.hypot(h) * 0.6 + relief.abs(),
                                    ),
                                };
                                if !seen {
                                    continue;
                                }
                            }
                            let key = Key { tensor, band: band_index as u16, display: mapping.display, level, tx, ty };
                            let keys = views.iter().map(|&view| TileKey { view, level, tx, ty });
                            let tiles: Vec<Arc<Tile>> = keys.clone().filter_map(|k| doc.store.get(k)).collect();
                            let complete = tiles.len() == views.len();
                            if !complete && ready && !keys.clone().any(|k| doc.store.failed(k)) {
                                info.missing_tiles += 1;
                                let dx = (wr.x + (tx as f64 + 0.5) * tile_w - canvas.camera.cx) * zoom;
                                let dy = (origin_y + (ty as f64 + 0.5) * tile_h - canvas.camera.cy) * zoom;
                                wanted.extend(keys.map(|k| ((dx * dx + dy * dy).sqrt() as f32, k)));
                            }
                            if let (true, Some(stats)) = (complete, &stats) {
                                let ptr = |i: usize| tiles.get(i).map_or(0, |t| Arc::as_ptr(t) as usize);
                                let signature = Signature {
                                    tiles: [ptr(0), ptr(1), ptr(2)],
                                    stats: Arc::as_ptr(stats) as usize,
                                    mapping_gen,
                                    highlight,
                                };
                                let current = self.columns.get(&key).is_some_and(|c| c.signature == signature);
                                if !current && budget > 0 {
                                    budget -= 1;
                                    use wgpu::util::DeviceExt;
                                    let data = instances(mapping, stats, &tiles, lo..hi, highlight);
                                    let buffer = (!data.is_empty()).then(|| {
                                        state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                            label: Some("columns of a tile"),
                                            contents: bytemuck::cast_slice(&data),
                                            usage: wgpu::BufferUsages::VERTEX,
                                        })
                                    });
                                    self.columns.insert(
                                        key,
                                        Columns {
                                            buffer,
                                            count: data.len() as u32,
                                            signature,
                                            preview: tiles[0].preview,
                                            last_used: self.frame,
                                        },
                                    );
                                } else if !current {
                                    info.pending_uploads = true;
                                }
                            } else if complete {
                                // The colour scale of a new token is not known yet.
                                info.waiting_scale += 1;
                            }
                            // Draw what there is, even if it is from before the last change.
                            if let Some(c) = self.columns.get_mut(&key) {
                                c.last_used = self.frame;
                                if c.buffer.is_some() && draws.len() < MAX_DRAWS {
                                    info.drawn_tiles += 1;
                                    info.preview_tiles += c.preview as usize;
                                    let ox = wr.x + tx as f64 * tile_w - canvas.camera.cx;
                                    let oz = origin_y + ty as f64 * tile_h - canvas.camera.cy;
                                    // From the middle of a spiral that climbs, which is exact, or
                                    // of the disc that is wound around a stem.
                                    let (mx, mz) = match (&helix, stem) {
                                        (Some(h), _) => (h.cx, h.cy),
                                        (_, Some(s)) => (s.cx, s.cy),
                                        // Or of the disc of the base of a plant.
                                        _ if let Some(p) = plant => (p.cx, p.cy),
                                        _ => (wr.x + tx as f64 * tile_w, origin_y + ty as f64 * tile_h),
                                    };
                                    let (mx, mz) = (wr.x + tx as f64 * tile_w - mx, origin_y + ty as f64 * tile_h - mz);
                                    let place = [
                                        ox as f32,
                                        oz as f32,
                                        texel_w as f32,
                                        texel_h as f32,
                                        up as f32,
                                        0.0,
                                        mx as f32,
                                        mz as f32,
                                    ];
                                    let mut told = [0.0; 12];
                                    told[..8].copy_from_slice(&coiled.unwrap_or(place));
                                    if let Some(s) = stem {
                                        told[0] = s.lean.rem_euclid(std::f64::consts::TAU) as f32;
                                        told[8..].copy_from_slice(&[
                                            s.turns as f32,
                                            s.long(spacing) as f32,
                                            s.width as f32,
                                            s.bend as f32,
                                        ]);
                                    }
                                    draws.push((told, key));
                                }
                            }
                        }
                    }
                }
            }
        }
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        doc.store.set_wanted(wanted.into_iter().map(|(_, k)| k).collect(), wanted_views);
        if info.pending_uploads {
            ui.ctx().request_repaint();
        }
        canvas.info = info;
        let frame = self.frame;
        if self.columns.len() > 600 {
            self.columns.retain(|_, c| frame - c.last_used < 120);
        }

        // ---- drawing -----------------------------------------------------------------------
        // A column of height 1 is this fraction of the ground the flat view shows, top to bottom.
        // Between stacked tensors it is a fixed part of the space from one to the next instead,
        // and on a spiral that climbs it is lower, so that the columns do not hide the slope.
        // On a coiled ribbon it is a part of the width of the ribbon, on a sphere a part of
        // its radius, and on a plant a part of how thick its stems are.
        let column = if coil.is_some() || sphere.is_some() || plant.is_some() {
            relief as f32
        } else if stacked {
            (doc.layout.lift_step * spacing * 0.4) as f32 * settings.column_height
        } else if helix.is_some() {
            (vh / zoom) as f32 * 0.03 * settings.column_height
        } else {
            (vh / zoom) as f32 * 0.09 * settings.column_height
        };
        // The light stands in the scene, or beside the camera and turns with it.
        let light = settings.light();
        let light: [f32; 3] = if settings.light_follows {
            std::array::from_fn(|i| eye.right[i] * light[0] + eye.up[i] * light[1] - eye.forward[i] * light[2])
        } else {
            light
        };
        let globals = Globals {
            view_proj: eye.view_proj(aspect, distance * 0.02, reach_far),
            params: [column, eye.right[0], eye.right[2], settings.lines as u8 as f32],
            helix: match (&helix, &coil, &sphere) {
                (_, Some(c), _) => [c.drop(1.0, spacing) as f32, 3.0, c.radius as f32, focus as f32],
                (_, _, Some(s)) => [s.radius as f32, 4.0, (s.radius - focus) as f32, 0.0],
                _ if let Some(p) = plant => [p.radius as f32, 5.0, 0.0, 0.0],
                (Some(h), _, _) => [(h.drop * spacing) as f32, if h.round { 2.0 } else { 1.0 }, 0.0, 0.0],
                _ => [0.0; 4],
            },
            coil: [focus as f32 + distance * self.pitch.cos(), 0.0, 0.0, 0.0],
            sphere: [pitch_sin as f32, pitch_cos as f32, 0.0, 0.0],
            up: [eye.up[0], eye.up[1], eye.up[2], 0.0],
            plant: [rooted[0] as f32, rooted[1] as f32, rooted[2] as f32, 0.0],
            eye: [eye.position[0], eye.position[1], eye.position[2], 0.0],
            light: [light[0], light[1], light[2], settings.shading.clamp(0.0, 4.0)],
        };
        state.queue.write_buffer(&gpu.globals, 0, bytemuck::bytes_of(&globals));
        let stride = gpu.tile_stride as usize;
        let mut tile_data = vec![0u8; draws.len() * stride];
        for (i, (place, _)) in draws.iter().enumerate() {
            tile_data[i * stride..i * stride + TILE_INFO as usize].copy_from_slice(bytemuck::bytes_of(place));
        }
        if !tile_data.is_empty() {
            state.queue.write_buffer(&gpu.tiles, 0, &tile_data);
        }
        let targets = gpu.targets.as_ref().expect("made by resize");
        let mut encoder =
            state.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("columns") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("columns"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.multisampled,
                    resolve_target: Some(&targets.resolved),
                    ops: wgpu::Operations {
                        // Clear, so that the background painted behind the picture shows through.
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Discard,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if settings.lines {
                pass.set_pipeline(&gpu.line_pipeline);
                pass.set_vertex_buffer(0, gpu.line_vertices.slice(..));
            } else {
                pass.set_pipeline(&gpu.pipeline);
                pass.set_vertex_buffer(0, gpu.vertices.slice(..));
                pass.set_index_buffer(gpu.indices.slice(..), wgpu::IndexFormat::Uint16);
            }
            for (i, (_, key)) in draws.iter().enumerate() {
                let columns = &self.columns[key];
                let Some(buffer) = &columns.buffer else { continue };
                pass.set_bind_group(0, &gpu.bind_group, &[(i * stride) as u32]);
                pass.set_vertex_buffer(1, buffer.slice(..));
                if settings.lines {
                    pass.draw(0..4, 0..columns.count);
                } else {
                    pass.draw_indexed(0..gpu.index_count, 0, 0..columns.count);
                }
            }
        }
        state.queue.submit([encoder.finish()]);

        painter.image(texture, rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        painter.text(
            rect.left_bottom() + vec2(8.0, -6.0),
            egui::Align2::LEFT_BOTTOM,
            if sphere.is_some() {
                "Drag to turn  ·  scroll to zoom"
            } else if coil.is_some() {
                "Drag to turn  ·  right-drag or Shift-drag to move up, down and around  ·  scroll to zoom"
            } else if stacked || plant.is_some() {
                "Drag to turn  ·  right-drag or Shift-drag to move up, down and sideways  ·  scroll to zoom"
            } else {
                "Drag to turn  ·  right-drag or Shift-drag to move  ·  scroll to zoom"
            },
            FontId::proportional(11.0),
            settings.background.text(),
        );

        if sorting {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Sorting all weights by value…",
                FontId::proportional(14.0),
                settings.background.text(),
            );
        }

        // ---- names -------------------------------------------------------------------------
        if !settings.labels {
            return;
        }
        // Where a point is on screen that is given from the point looked at, and how many pixels
        // one weight is wide there.
        let spot = |p: [f32; 4]| -> Option<(egui::Pos2, f32)> {
            let m = &globals.view_proj;
            let clip: Vec<f32> = (0..4).map(|r| (0..4).map(|c| m[c * 4 + r] * p[c]).sum()).collect();
            if clip[3] <= distance * 0.02 {
                return None;
            }
            let at = pos2(
                rect.center().x + clip[0] / clip[3] * rect.width() / 2.0,
                rect.center().y - clip[1] / clip[3] * rect.height() / 2.0,
            );
            Some((at, zoom as f32 * distance / clip[3]))
        };
        // Where a point of the layout, lifted to the top of the tallest column, is on screen,
        // and how many pixels one weight is wide there.
        let place = |x: f64, y: f64, up: f64| -> Option<(egui::Pos2, f32)> {
            let mut p =
                [(x - canvas.camera.cx) as f32, up as f32 + column.max(0.0), (y - canvas.camera.cy) as f32, 1.0];
            if coil.is_some() {
                // The one name of a coiled ribbon stands on top of it, on the axis.
                p = [(-focus * yaw_sin) as f32, sunk as f32, (-focus * yaw_cos) as f32, 1.0];
            }
            if let Some(s) = &sphere {
                // The one name of a sphere stands just above it, as the camera sees it.
                let over = (s.radius + relief.abs()) * 1.08;
                let at: [f32; 3] = std::array::from_fn(|i| over as f32 * eye.up[i] - (focus * towards[i]) as f32);
                p = [at[0], at[1], at[2], 1.0];
            }
            spot(p)
        };
        // Nearest first, so that when names would overlap the one in front is kept.
        let mut labels: Vec<(f32, egui::Pos2, String, bool, Explained)> = Vec::new();
        // A name sits in the middle of its tensor, or, in a stack, where the others do not
        // hide it: on the edge that faces the camera.
        let (sin, cos) = (self.yaw.sin() as f64, self.yaw.cos() as f64);
        let anchor = |r: &llm_microscope::layout::Rect64| {
            let centre = (r.x + r.w / 2.0, r.y + r.h / 2.0);
            if !stacked {
                return centre;
            }
            let t = (r.w / 2.0 / sin.abs().max(1e-6)).min(r.h / 2.0 / cos.abs().max(1e-6));
            (centre.0 + sin * t, centre.1 + cos * t)
        };
        // How high the weights at a point of the layout are above the point looked at.
        let lifted = |tensor: Option<u32>, x: f64, y: f64| match (&helix, tensor) {
            (Some(h), _) => helix_ground(h, spacing, x, y) - height,
            (None, Some(t)) => doc.layout.lift_of(t) * spacing - height,
            // On the ground, which only under a plant is not where the camera looks.
            (None, None) => -height,
        };
        for &tensor in &named {
            let Some(wr) = doc.layout.rect(tensor) else { continue };
            let (x, y) = anchor(&wr);
            let Some((at, scale)) = place(x, y, lifted(Some(tensor), x, y)) else { continue };
            let what = Explained::Tensor(tensor);
            let explained = canvas.explained == Some(what);
            let room = if stacked {
                wr.w.max(wr.h) as f32 * scale > 170.0
            } else {
                wr.w as f32 * scale > 170.0 && wr.h as f32 * scale > 40.0
            };
            if room || explained {
                let rank = if explained { f32::INFINITY } else { scale };
                labels.push((rank, at, doc.title(tensor), *selected == Some(tensor), what));
            }
        }
        for (index, group) in doc.layout.groups.iter().enumerate() {
            if !group.rect.intersects(&reach) {
                continue;
            }
            let r = &group.rect;
            let (x, y) = anchor(r);
            let lowest = group.tensors.iter().map(|&t| doc.layout.lift_of(t)).fold(f64::INFINITY, f64::min);
            let up = if stacked && lowest.is_finite() { lowest * spacing - height } else { lifted(None, x, y) };
            if stacked && up.abs() > storeys {
                continue;
            }
            // The name of a stem of a plant stands at its end.
            let stem = plant.and_then(|p| p.stem(index));
            let found = match stem {
                Some(s) => {
                    let end = s.axis(1.0, spacing)[0];
                    spot([(rooted[0] + end[0]) as f32, (rooted[1] + end[1]) as f32, (rooted[2] + end[2]) as f32, 1.0])
                }
                None => place(x, y, up),
            };
            let Some((at, scale)) = found else { continue };
            // Only while the tensors inside are too small to carry their own names, or while
            // its explanation is open. An open one is placed first, so that it is not dropped.
            let width = match (&coil, &sphere, stem) {
                (Some(c), _, _) => 2.0 * c.radius,
                (_, Some(s), _) => 2.0 * s.radius,
                (_, _, Some(s)) => s.long(spacing) / 2.0,
                _ => r.w,
            } as f32
                * scale;
            let what = Explained::Group(index);
            let explained = canvas.explained == Some(what);
            // The name of a sphere stays for as long as all of the sphere is in view.
            let most = if sphere.is_some() { rect.width().min(rect.height()) } else { 700.0 };
            if (width > 60.0 && width < most) || explained {
                let rank = if explained { f32::INFINITY } else { scale };
                labels.push((rank, at, group.label.clone(), false, what));
            }
        }
        labels.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut taken: Vec<Rect> = Vec::new();
        let mut open = None;
        for (_, at, text, selected, what) in labels {
            let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
            let frame = Rect::from_center_size(at, galley.size() + vec2(8.0, 4.0));
            if !rect.contains_rect(frame) || taken.iter().any(|t| t.intersects(frame.expand(3.0))) {
                continue;
            }
            taken.push(frame);
            // A name opens and closes the explanation of its block or tensor.
            let explained = canvas.explained == Some(what);
            let response = ui
                .interact(frame, ui.scope_id().with(("name", format!("{what:?}"))), Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("Click for what this is for");
            if response.clicked() {
                canvas.explained = (!explained).then_some(what);
            }
            if explained {
                open = Some((what, frame.center_bottom()));
            }
            painter.rect_filled(frame, 3.0, Color32::from_black_alpha(190));
            if selected || explained || response.hovered() {
                let accent = egui::Stroke::new(1.5, Color32::from_rgb(255, 176, 46));
                painter.rect_stroke(frame, 3.0, accent, egui::StrokeKind::Outside);
            }
            painter.galley(frame.min + vec2(4.0, 2.0), galley, Color32::WHITE);
        }
        if let Some((what, at)) = open
            && let Some((title, text)) = doc.explain(what)
            && super::canvas::paint_explanation(ui, &painter, rect, at, &title, &text)
        {
            canvas.explained = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_sight_meets_the_coil_outside_or_through_it_inside() {
        let coil = Coil { row: 600.0, band: 20.0, bands: 20.0, radius: 100.0 };
        let around = std::f64::consts::TAU * coil.radius;
        // Where a place on the ribbon is, as `coil_hit` is given its points.
        let point = |along: f64, across: f64, spacing: f64| {
            let angle = along / coil.radius;
            [coil.radius * angle.sin(), -coil.drop(along, spacing) - across, coil.radius * angle.cos()]
        };
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6;
        for spacing in [1.0, 2.0] {
            for (along, across) in [(30.0, 4.0), (3.3 * around, 10.0), (7.0 * around + 50.0, 19.5)] {
                let at = point(along, across, spacing);
                // From outside, at an angle from above: the place aimed at.
                let from = [at[0] * 3.0, at[1] + 70.0, at[2] * 3.0];
                let hit = coil_hit(&coil, spacing, from, std::array::from_fn(|i| at[i] - from[i])).unwrap();
                assert!(near(hit, coil.flat(along, across)), "{hit:?}");
            }
            // Level through the axis from the other side. In the middle of the ribbon the line
            // comes in between two turns over there, and meets the inside of this one.
            let (along, across) = (4.25 * around, 10.0);
            let at = point(along, across, spacing);
            let from = [-3.0 * at[0], at[1], -3.0 * at[2]];
            let through = [at[0], 0.0, at[2]];
            assert!(near(coil_hit(&coil, spacing, from, through).unwrap(), coil.flat(along, across)));
            // Looking the other way there is nothing.
            assert_eq!(coil_hit(&coil, spacing, from, through.map(|t| -t)), None);
        }
        // Where the turn on the other side is in the way, that one is met: half a turn back.
        let (along, across) = (4.25 * around, 2.0);
        let at = point(along, across, 1.0);
        let hit = coil_hit(&coil, 1.0, [-3.0 * at[0], at[1], -3.0 * at[2]], [at[0], 0.0, at[2]]).unwrap();
        assert!(near(hit, coil.flat(along - around / 2.0, across + 0.75 * coil.band)), "{hit:?}");
        // Beside the coil, above it and below it nothing is met.
        assert_eq!(coil_hit(&coil, 1.0, [150.0, -50.0, -400.0], [0.0, 0.0, 1.0]), None);
        assert_eq!(coil_hit(&coil, 1.0, [0.0, 50.0, -400.0], [0.0, 0.0, 1.0]), None);
        assert_eq!(coil_hit(&coil, 1.0, [0.0, -coil.height(1.0) - 50.0, -400.0], [0.0, 0.0, 1.0]), None);
        assert_eq!(coil_hit(&coil, 1.0, [0.0, 50.0, 0.0], [0.0, -1.0, 0.0]), None);
    }

    #[test]
    fn a_line_of_sight_meets_a_plant_on_a_stem_or_on_its_base() {
        let stem =
            |cx: f64, lean: f64, bend: f64| Stem { cx, cy: 50.0, turns: 101.5, length: 400.0, width: 40.0, lean, bend };
        let plant = Plant {
            base: 0,
            cx: 1000.0,
            cy: 2000.0,
            radius: 300.0,
            stems: vec![None, Some(stem(5000.0, 0.0, 1.2)), Some(stem(6000.0, 3.0, 0.4))],
        };
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3;
        for spacing in [1.0, 2.0] {
            for (index, x, y) in [(1, 60.5, -20.25), (1, -10.0, 85.0), (2, 30.0, 70.5), (2, -55.0, -5.5)] {
                let s = plant.stems[index].unwrap();
                // From straight outside the place on the stem: the place aimed at.
                let (on, out) = (s.at(x, y, (x, y), 0.0, spacing), s.at(x, y, (x, y), 30.0, spacing));
                let hit = plant_hit(&plant, spacing, out, std::array::from_fn(|i| on[i] - out[i])).unwrap();
                assert!(near(hit, (s.cx + x, s.cy + y)), "{index} {x} {y}: {hit:?}");
                // From the middle of the stem there, its inside is met at the same place.
                let within = s.at(x, y, (x, y), -s.radius(s.along(x.hypot(y) + Stem::round(x, y))), spacing);
                let hit = plant_hit(&plant, spacing, within, std::array::from_fn(|i| on[i] - within[i])).unwrap();
                assert!(near(hit, (s.cx + x, s.cy + y)), "inside {index} {x} {y}: {hit:?}");
            }
        }
        // Straight down beside the stems the base is met, where it is in the layout; beyond
        // its rim and looking up there is nothing.
        let on = plant.ground(-200.0, 50.0, 0.0);
        let down = plant_hit(&plant, 1.0, [on[0], 900.0, on[2]], [0.0, -1.0, 0.0]).unwrap();
        assert!(near(down, (800.0, 2050.0)) && on[1] < -50.0);
        assert_eq!(plant_hit(&plant, 1.0, [-400.0, 900.0, 50.0], [0.0, -1.0, 0.0]), None);
        assert_eq!(plant_hit(&plant, 1.0, [-200.0, 900.0, 50.0], [0.0, 1.0, 0.0]), None);
        assert_eq!(plant_hit(&plant, 1.0, [-200.0, 900.0, 50.0], [0.0; 3]), None);
        // A stem in front of the base hides it.
        let s = plant.stems[1].unwrap();
        let top = s.at(-70.0, 0.25, (-70.0, 0.25), 0.0, 1.0);
        let over = plant_hit(&plant, 1.0, [top[0], top[1] + 500.0, top[2]], [0.0, -1.0, 0.0]).unwrap();
        assert!(over.0 > 4000.0, "{over:?}");
    }

    #[test]
    fn the_camera_looks_at_the_axis_of_a_coil_from_afar_and_at_the_ribbon_from_close_by() {
        let coil = Coil { row: 600.0, band: 20.0, bands: 20.0, radius: 100.0 };
        let coil_focus = |coil: &Coil, distance: f64| focus_of(coil.radius, distance);
        assert_eq!((coil_focus(&coil, 4000.0), coil_focus(&coil, 400.0), coil_focus(&coil, 0.0)), (0.0, 0.0, 100.0));
        let mut last = 0.0;
        for distance in [300.0, 200.0, 100.0, 10.0] {
            let focus = coil_focus(&coil, distance);
            assert!(focus > last && focus < coil.radius);
            last = focus;
        }
    }

    #[test]
    fn a_line_of_sight_meets_the_sphere_on_the_side_it_comes_from() {
        let sphere = Sphere { width: 600.0, rows: 400.0, radius: 100.0 };
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6;
        for (x, y) in [(30.5, 4.5), (299.0, 200.0), (580.25, 390.5), (1.0, 100.0), (450.0, 0.5)] {
            let at = sphere.at(x, y);
            // From straight above the place, and from the side at an angle: the place aimed at.
            let above = at.map(|p| p * 3.0);
            assert!(near(sphere_hit(&sphere, above, at.map(|p| -p)).unwrap(), (x, y)));
            let from = [at[0] * 1.5 + 20.0, at[1] * 1.5 - 10.0, at[2] * 1.5 + 15.0];
            let hit = sphere_hit(&sphere, from, std::array::from_fn(|i| at[i] - from[i])).unwrap();
            assert!(near(hit, (x, y)), "{hit:?}");
            // Through the middle from the other side, the place opposite is met and not this one.
            let through = sphere_hit(&sphere, at.map(|p| -p * 3.0), at).unwrap();
            assert!(near(through, sphere.flat(at.map(|p| -p))) && !near(through, (x, y)));
            // Looking away from the sphere there is nothing.
            assert_eq!(sphere_hit(&sphere, above, at), None);
        }
        // Beside the sphere nothing is met, and a line that only touches it meets it there.
        assert_eq!(sphere_hit(&sphere, [150.0, 0.0, -400.0], [0.0, 0.0, 1.0]), None);
        assert_eq!(sphere_hit(&sphere, [0.0, 100.5, -400.0], [0.0, 0.0, 1.0]), None);
        assert!(sphere_hit(&sphere, [0.0, 99.5, -400.0], [0.0, 0.0, 1.0]).is_some_and(|(_, y)| y < 2.0));
        assert_eq!(sphere_hit(&sphere, [0.0, 0.0, -400.0], [0.0; 3]), None);
    }

    #[test]
    fn all_of_a_sphere_fits_the_view_and_the_camera_stays_outside_it() {
        let sphere = Sphere { width: 600.0, rows: 400.0, radius: 100.0 };
        for (vw, vh) in [(1200.0, 800.0), (500.0, 900.0)] {
            let zoom = sphere_fit(&sphere, vw, vh);
            // As `Scene::show` places the camera: looking at the middle from where the sphere
            // is seen whole, both across the view and up it.
            let distance = vh / zoom / 2.0 / (FOV as f64 / 2.0).tan();
            assert_eq!(focus_of(sphere.radius, distance), 0.0);
            let seen = (sphere.radius / distance).asin().tan() / (FOV as f64 / 2.0).tan();
            assert!(seen < 0.9 && seen * vh / vw.min(vh) > 0.7, "{seen}");
            assert!(seen * vh / vw < 0.9);
        }
        // However close the camera comes, it is above the surface.
        for distance in [1000.0, 399.0, 100.0, 1.0, 1e-3] {
            assert!(focus_of(sphere.radius, distance) + distance > sphere.radius + 0.7 * distance);
        }
    }

    #[test]
    fn the_eye_sees_what_is_in_front_of_it() {
        let eye = Eye::new(0.6, 0.3, 100.0);
        let (aspect, far) = (1.5, 640.0);
        assert!(eye.sees([0.0; 3], 1.0, aspect, far));
        // Behind the camera, beyond what is drawn, and far to the side.
        assert!(!eye.sees(eye.position.map(|p| p * 1.5), 10.0, aspect, far));
        assert!(!eye.sees(eye.position.map(|p| -p * 8.0), 10.0, aspect, far));
        assert!(!eye.sees(eye.right.map(|r| r * 100.0), 10.0, aspect, far));
        // A ball that reaches into view is seen, however far to the side its middle is.
        assert!(eye.sees(eye.right.map(|r| r * 100.0), 60.0, aspect, far));
        // Further round a coil, in the direction its ribbon runs, is further right on screen.
        let on = |angle: f32| [50.0 * angle.sin(), 0.0, 50.0 * angle.cos()];
        assert!(dot(on(0.7), eye.right) > dot(on(0.6), eye.right));
    }

    #[test]
    fn a_line_of_sight_meets_the_helix_where_it_first_touches_it() {
        for round in [false, true] {
            let helix = Helix { round, cx: 10.5, cy: 10.5, rings: 10.0, drop: 1.0 };
            for spacing in [1.0, 2.5] {
                // Straight down, the point below is met.
                let down = helix_hit(&helix, spacing, [13.5, 100.0, 9.0], [0.0, -1.0, 0.0]).unwrap();
                assert!((down.0 - 13.5).abs() < 1e-9 && (down.1 - 9.0).abs() < 1e-9);
                // At an angle from the side the point faces, the point aimed at is met.
                let (x, y) = (helix.cx + 4.0, helix.cy - 1.5);
                let up = helix_ground(&helix, spacing, x, y);
                assert!(up > 0.0 && up < helix.top() * spacing);
                let towards = [0.6, 0.5, -0.2];
                let from = [x + towards[0] * 50.0, up + towards[1] * 50.0, y + towards[2] * 50.0];
                let hit = helix_hit(&helix, spacing, from, towards.map(|t| -t)).unwrap();
                assert!((hit.0 - x).abs() < 1e-3 && (hit.1 - y).abs() < 1e-3, "{hit:?}");
                // Beside it and above it nothing is met.
                assert_eq!(helix_hit(&helix, spacing, [100.0, 5.0, 100.0], [1.0, 0.0, 0.0]), None);
                assert_eq!(helix_hit(&helix, spacing, [-50.0, 40.0, 10.5], [1.0, 0.0, 0.0]), None);
            }
            // Beyond the rim the ground is level, and the middle is the top.
            assert_eq!(helix_ground(&helix, 2.0, 500.0, 10.5), 0.0);
            assert_eq!(helix_ground(&helix, 2.0, 10.5, 10.5), 2.0 * helix.top());
        }
    }
}
