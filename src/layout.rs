//! Placing every tensor on one canvas. World units are weights: a tensor of `rows × cols`
//! occupies a rectangle `cols` wide and `rows` tall.

use crate::pyramid::spiral::Order;
use crate::pyramid::{ALL, ROUND, ROUND_BACK, SPIRAL, SPIRAL_BACK, WHOLE, disc, disc_of};
use crate::source::Model;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect64 {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect64 {
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    pub fn intersects(&self, o: &Rect64) -> bool {
        self.x < o.right() && o.x < self.right() && self.y < o.bottom() && o.y < self.bottom()
    }
    pub fn union(&self, o: &Rect64) -> Rect64 {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect64 { x, y, w: self.right().max(o.right()) - x, h: self.bottom().max(o.bottom()) - y }
    }
}

#[derive(Clone, Debug)]
pub struct Group {
    /// For example `blk.12`, or `model` for tensors that belong to no numbered block.
    pub label: String,
    pub tensors: Vec<u32>,
    pub rect: Rect64,
}

/// A run of consecutive rows of a tensor, drawn as one rectangle. Most tensors have a single
/// band; very tall ones (a vocabulary-sized embedding, say) are cut into several bands placed
/// side by side so that they stay compact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub rect: Rect64,
    pub row0: u64,
    pub rows: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// Bounding rectangle of each tensor; `None` for tensors without weights.
    pub rects: Vec<Option<Rect64>>,
    /// The bands of each tensor, left to right.
    pub bands: Vec<Vec<Band>>,
    pub groups: Vec<Group>,
    pub bounds: Rect64,
    /// The width every tensor's weights are wrapped to; 0 when tensors keep their shape.
    pub wrap: u32,
    /// The rectangle of all weights in order of value and the width of its rows, when that is
    /// what is laid out, or the square of all weights wound into a spiral and its side. It is
    /// drawn as the tensor [`ALL`], or as [`SPIRAL`], [`ROUND`] and the like.
    pub all: Option<(Band, u32)>,
    /// The square of each group whose weights are wound into a round spiral of their own, where
    /// that is what is laid out. It is drawn as the tensor [`disc`] of the group.
    pub discs: Vec<Option<Band>>,
    /// How high each tensor floats above the first one, where the tensors are stacked one
    /// above the other instead of lying side by side. Empty in every other arrangement.
    pub lift: Vec<f64>,
    /// The distance from one tensor of the stack to the next.
    pub lift_step: f64,
    /// How the spiral of all weights climbs, where it is drawn as a helix. `None` in every
    /// other arrangement.
    pub helix: Option<Helix>,
    /// How the rectangle of all tensors is cut into a ribbon and coiled, where that is what is
    /// drawn. `None` in every other arrangement.
    pub coil: Option<Coil>,
    /// How the rectangle of all tensors is wrapped around a sphere, where that is what is
    /// drawn. `None` in every other arrangement.
    pub sphere: Option<Sphere>,
    /// Which of the discs of the groups is the base of a plant and how the others grow out of
    /// it as stems, where that is what is drawn. `None` in every other arrangement.
    pub plant: Option<Plant>,
}

/// How far from upright the end of the outermost stem of a plant has turned: past level, so
/// that the outer stems droop.
const PLANT_DROOP: f64 = 2.0;
/// How wide a stem is at its end at most, as a part of its length.
const STEM_FLARE: f64 = 0.14;
/// How much of the room between the ends of neighbouring stems a stem takes up.
const STEM_ROOM: f64 = 0.26;
/// How thick a stem is at its root, as a part of how thick it is at its end: enough to be
/// seen standing on the base.
pub const STEM_ROOT: f64 = 0.06;
/// The angle from one stem to the next around the plant: the golden angle, as leaves have it.
const STEM_TURN: f64 = 2.399_963_229_728_653;

/// The discs of the groups as a plant: the largest is its base, a slice off the top of a
/// sphere, and every other one is a stem that grows from the top of the base.
#[derive(Clone, Debug, PartialEq)]
pub struct Plant {
    /// The group whose disc is the base.
    pub base: usize,
    /// The middle of the base in the layout: where the stems start.
    pub cx: f64,
    pub cy: f64,
    /// The radius of the base.
    pub radius: f64,
    /// The stem of each group; `None` for the base and for groups without weights.
    pub stems: Vec<Option<Stem>>,
}

impl Plant {
    /// The stem of a group.
    pub fn stem(&self, group: usize) -> Option<&Stem> {
        self.stems.get(group)?.as_ref()
    }

    /// How far below its top the rim of the base is. The base is a slice off the top of a
    /// sphere whose radius is that of the disc: the middle of the disc is the top of the
    /// sphere, where the stems start, and the rim is a third of the way down to its equator
    /// as an angle. Every weight has the same share of the slice as it has of the disc.
    pub fn depth(&self) -> f64 {
        self.radius / 2.0
    }

    /// Where a point of the disc of the base is on the slice of the sphere, given relative to
    /// the middle of the disc: across, up and along the ground, from the top of the sphere.
    /// `out` is how far it stands out from the sphere.
    pub fn ground(&self, x: f64, y: f64, out: f64) -> [f64; 3] {
        let ball = self.radius.max(1e-300);
        let far = (x * x + y * y).min(4.0 * ball * ball);
        let part = far / (4.0 * ball * ball);
        let wide = (1.0 - part).sqrt();
        // The direction that points out of the sphere there.
        let away = [x * wide / ball, 1.0 - 2.0 * part, y * wide / ball];
        [x * wide + out * away[0], -far / (2.0 * ball) + out * away[1], y * wide + out * away[2]]
    }

    /// The point of the disc of the base, relative to its middle, that a point of the slice of
    /// the sphere is, given as `ground` gives its own. `None` below the rim.
    pub fn flat(&self, point: [f64; 3]) -> Option<(f64, f64)> {
        let down = -point[1];
        if !(0.0..=self.depth()).contains(&down) {
            return None;
        }
        let (far, beside) = ((2.0 * self.radius * down).sqrt(), point[0].hypot(point[2]));
        Some(if beside > 0.0 { (point[0] * far / beside, point[2] * far / beside) } else { (0.0, 0.0) })
    }

    /// How far from the middle of the base any of the plant is at most, and how high above it.
    pub fn reach(&self, spacing: f64) -> (f64, f64) {
        let mut reach = (self.radius * 0.75f64.sqrt(), 0.0f64);
        for stem in self.stems.iter().flatten() {
            let [end, _, _] = stem.axis(1.0, spacing);
            reach.0 = reach.0.max(end[0].hypot(end[2]) + stem.width);
            // A stem that droops is highest where it is level.
            let level = (std::f64::consts::FRAC_PI_2 / stem.bend).min(1.0);
            reach.1 = reach.1.max(stem.axis(level, spacing)[0][1] + stem.width);
        }
        reach
    }
}

/// One disc of a plant drawn as a stem. The round spiral of the disc is a tight helix around
/// the stem: every ring of the disc is one turn of it, the middle of the disc is the root and
/// the rim is the end. The stem is thin at the root and widens towards its end like a trumpet,
/// by as much as gives every weight the same share of its surface as it has of the disc. It
/// starts upright and bends over to one side along an arc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stem {
    /// The middle of its disc in the layout.
    pub cx: f64,
    pub cy: f64,
    /// Turns the helix makes from the root to the end: the rings of the disc.
    pub turns: f64,
    /// The length of the stem.
    pub length: f64,
    /// Its radius at the end.
    pub width: f64,
    /// The side it bends over to, as an angle around the plant.
    pub lean: f64,
    /// How far from upright its end has turned.
    pub bend: f64,
}

impl Stem {
    /// The stem of a disc of `rings` rings whose middle is at `cx`, `cy`, with a radius at the
    /// end that is `flare` times its length.
    fn new(cx: f64, cy: f64, rings: f64, flare: f64, lean: f64, bend: f64) -> Self {
        // As much surface as the disc has area: that of a trumpet is a third of the length
        // times the circumference at the end.
        let length = rings * (1.5 / flare).sqrt();
        Stem { cx, cy, turns: rings + 1.5, length, width: flare * length, lean, bend: bend.max(1e-3) }
    }

    /// How far round its ring a point of the disc is, given relative to the middle of the disc:
    /// 0 to 1, anticlockwise from the right as seen on the flat disc, where y points down.
    pub fn round(x: f64, y: f64) -> f64 {
        ((-y).atan2(x) / std::f64::consts::TAU).rem_euclid(1.0)
    }

    /// How far along the stem the helix is after `turns`: 0 at the root, 1 at the end.
    pub fn along(&self, turns: f64) -> f64 {
        (turns / self.turns).clamp(0.0, 1.0).powf(2.0 / 3.0)
    }

    /// The turns the helix has made `along` the stem.
    pub fn turns_at(&self, along: f64) -> f64 {
        self.turns * along.clamp(0.0, 1.0).powf(1.5)
    }

    /// The radius of the stem `along` it.
    pub fn radius(&self, along: f64) -> f64 {
        self.width * (STEM_ROOT + (1.0 - STEM_ROOT) * along * along)
    }

    /// The length of the stem when `spacing` stretches it.
    pub fn long(&self, spacing: f64) -> f64 {
        self.length * spacing
    }

    /// The middle of the stem `along` it, and the two directions across it there: the one in
    /// which it bends and the level one. All are given across, up and along the ground, from
    /// the middle of the base.
    pub fn axis(&self, along: f64, spacing: f64) -> [[f64; 3]; 3] {
        let (sin, cos) = self.lean.sin_cos();
        let arc = self.long(spacing) / self.bend;
        let (s, c) = (self.bend * along).sin_cos();
        // Out from the foot by 1 − cos, worked out so that it is exact for a small bend.
        let half = (self.bend * along / 2.0).sin();
        let out = arc * 2.0 * half * half;
        [[out * cos, arc * s, out * sin], [c * cos, -s, c * sin], [-sin, 0.0, cos]]
    }

    /// Where a point of the disc is on the stem, given relative to the middle of the disc. The
    /// ring it is counted on is the one that `near`, another such point, is on: the corners of
    /// a cell are all placed as its middle is, also where a ring ends and the next begins.
    pub fn at(&self, x: f64, y: f64, near: (f64, f64), out: f64, spacing: f64) -> [f64; 3] {
        let round = Self::round(near.0, near.1);
        let more = Self::round(x, y) - round;
        let round = round + more - more.round();
        let along = self.along(x.hypot(y) + round);
        let [middle, bent, level] = self.axis(along, spacing);
        let far = self.radius(along) + out;
        let (sin, cos) = (std::f64::consts::TAU * round).sin_cos();
        std::array::from_fn(|i| middle[i] + far * (cos * bent[i] + sin * level[i]))
    }

    /// The point of the disc, relative to its middle, that lies `along` the stem at `angle`
    /// around it.
    pub fn flat(&self, along: f64, angle: f64) -> (f64, f64) {
        let round = (angle / std::f64::consts::TAU).rem_euclid(1.0);
        let far = (self.turns_at(along) - round).max(0.0);
        let (sin, cos) = (std::f64::consts::TAU * round).sin_cos();
        (far * cos, -far * sin)
    }

    /// For a point given as `axis` gives its own: how far along the stem it is, at which angle
    /// around it, and how far from its middle. `None` before the root and beyond the end.
    pub fn around(&self, point: [f64; 3], spacing: f64) -> Option<(f64, f64, f64)> {
        let (sin, cos) = self.lean.sin_cos();
        let arc = self.long(spacing) / self.bend;
        // In the plane the stem bends in: out from the foot and up, and beside that plane.
        let (out, up, beside) = (point[0] * cos + point[2] * sin, point[1], point[2] * cos - point[0] * sin);
        let along = up.atan2(arc - out) / self.bend;
        let inwards = arc - (arc - out).hypot(up);
        (0.0..=1.0).contains(&along).then(|| (along, beside.atan2(inwards), inwards.hypot(beside)))
    }
}

/// The rectangle of all weights wrapped around a sphere: its width goes once around, and its
/// rows go from the top pole down to the bottom one. A row is a ring at one height, and equal
/// steps down the rectangle are equal steps down the axis, which gives every weight the same
/// share of the surface: one unit of area, as in the rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    /// The width of the rectangle: what goes once around.
    pub width: f64,
    /// The rows of the rectangle: what goes from pole to pole.
    pub rows: f64,
    pub radius: f64,
}

impl Sphere {
    /// The sphere of a rectangle of `rows` rows of `width` weights.
    fn new(width: u64, rows: u64) -> Self {
        let (width, rows) = (width.max(1) as f64, rows.max(1) as f64);
        Sphere { width, rows, radius: (width * rows / (4.0 * std::f64::consts::PI)).sqrt() }
    }

    /// How far around the sphere a column of the rectangle is, as an angle from where the
    /// rectangle starts.
    pub fn around(&self, x: f64) -> f64 {
        std::f64::consts::TAU * x / self.width
    }

    /// How far down the axis a row of the rectangle is: 0 at the top pole, 1 at the bottom.
    pub fn down(&self, y: f64) -> f64 {
        (y / self.rows).clamp(0.0, 1.0)
    }

    /// Where a point of the rectangle is, from the middle of the sphere: across, up and
    /// towards the side where the rectangle starts. From there it goes round towards the first.
    pub fn at(&self, x: f64, y: f64) -> [f64; 3] {
        let (angle, down) = (self.around(x), self.down(y));
        // Worked out from both poles, so that it is exact close to either.
        let out = 2.0 * (down * (1.0 - down)).sqrt();
        [self.radius * out * angle.sin(), self.radius * (1.0 - 2.0 * down), self.radius * out * angle.cos()]
    }

    /// The point of the rectangle that lies in the direction of `point` from the middle of the
    /// sphere.
    pub fn flat(&self, point: [f64; 3]) -> (f64, f64) {
        let far = point.iter().map(|p| p * p).sum::<f64>().sqrt().max(1e-300);
        let turn = point[0].atan2(point[2]).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
        let down = (1.0 - point[1] / far) / 2.0;
        // Never beyond the last column or the last row.
        let inside = |part: f64, of: f64| (part * of).clamp(0.0, of.next_down());
        (inside(turn, self.width), inside(down, self.rows))
    }
}

/// Turns a coil is given, more or less.
const COIL_TURNS: f64 = 12.0;
/// How tall a coil is made, as a multiple of its width.
const COIL_ASPECT: f64 = 2.2;
/// The space between two turns of a coil, as a part of the width of its ribbon.
const COIL_GAP: f64 = 0.5;

/// A ribbon of all weights coiled around an upright cylinder. The rectangle of all tensors in
/// file order is cut into bands of `band` rows, and each band follows the one above it along
/// the ribbon. The ribbon starts at the top and descends steadily as it winds, with space
/// between one turn and the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coil {
    /// The width of the rectangle: how far along the ribbon one band reaches.
    pub row: f64,
    /// Rows of the rectangle in one band: the width of the ribbon.
    pub band: f64,
    /// Bands that the rectangle is cut into.
    pub bands: f64,
    /// The radius of the cylinder.
    pub radius: f64,
}

impl Coil {
    /// The coil of a rectangle of `rows` rows of `width` weights.
    fn new(width: u64, rows: u64) -> Self {
        let (row, tall) = (width.max(1) as f64, rows.max(1) as f64);
        // The ribbon as wide as makes a coil of the wanted shape with the wanted turns.
        let rise = 1.0 + COIL_GAP;
        let band = (row * tall * COIL_ASPECT / (rise * std::f64::consts::PI * COIL_TURNS * COIL_TURNS)).sqrt();
        let band = band.round().clamp(1.0, tall);
        let bands = (tall / band).ceil();
        // The radius that gives the shape, now that the ribbon has its whole number of bands.
        let radius = (bands * row * rise * band / (4.0 * std::f64::consts::PI * COIL_ASPECT)).sqrt();
        Coil { row, band, bands, radius }
    }

    /// The length of the ribbon.
    pub fn length(&self) -> f64 {
        self.bands * self.row
    }

    /// How far one turn lies below the one before it. `spacing` stretches the space between
    /// them, so the turns never overlap.
    pub fn pitch(&self, spacing: f64) -> f64 {
        self.band * (1.0 + COIL_GAP * spacing)
    }

    /// How far below its start the upper edge of the ribbon is, `along` it.
    pub fn drop(&self, along: f64, spacing: f64) -> f64 {
        self.pitch(spacing) * along / (std::f64::consts::TAU * self.radius)
    }

    /// The height of the whole coil.
    pub fn height(&self, spacing: f64) -> f64 {
        self.drop(self.length(), spacing) + self.band
    }

    /// Where a point of the rectangle is on the ribbon: how far along it and how far across.
    pub fn ribbon(&self, x: f64, y: f64) -> (f64, f64) {
        let band = (y / self.band).floor().clamp(0.0, self.bands - 1.0);
        (band * self.row + x, y - band * self.band)
    }

    /// The point of the rectangle that lies `along` and `across` the ribbon.
    pub fn flat(&self, along: f64, across: f64) -> (f64, f64) {
        let band = (along / self.row).floor().clamp(0.0, self.bands - 1.0);
        (along - band * self.row, band * self.band + across)
    }

    /// The place on the ribbon, along and across it, that lies at `angle` around the cylinder,
    /// counted from where the ribbon starts, and `depth` below its top. `None` in the space
    /// between the turns and beyond the ends.
    pub fn at(&self, angle: f64, depth: f64, spacing: f64) -> Option<(f64, f64)> {
        let pitch = self.pitch(spacing);
        let turn = angle.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
        // Below the upper edge of the first turn at this angle, turn after turn.
        let below = depth - pitch * turn;
        let turns = (below / pitch).floor();
        let across = below - turns * pitch;
        let along = (turns + turn) * std::f64::consts::TAU * self.radius;
        (below >= 0.0 && across < self.band && along < self.length()).then_some((along, across))
    }
}

/// How tall a helix is made, as a multiple of its width.
const HELIX_ASPECT: f64 = 0.7;

/// A spiral of all weights that climbs as it winds: the middle, where the file starts, is the
/// top, and every turn outwards lies one step lower, down to the rim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Helix {
    /// Whether the spiral is the round one.
    pub round: bool,
    /// The middle of the spiral in the layout.
    pub cx: f64,
    pub cy: f64,
    /// Rings around the middle cell.
    pub rings: f64,
    /// How far one turn of the spiral descends.
    pub drop: f64,
}

impl Helix {
    /// The helix of a spiral of `rings` rings that fills the square `rect`.
    fn new(round: bool, rect: &Rect64, rings: u64) -> Self {
        let mut helix =
            Helix { round, cx: rect.x + rect.w / 2.0, cy: rect.y + rect.h / 2.0, rings: rings as f64, drop: 0.0 };
        helix.drop = HELIX_ASPECT * rect.w / helix.turns_in_all();
        helix
    }

    /// Turns from the middle to just past the rim.
    fn turns_in_all(&self) -> f64 {
        self.rings + 1.5
    }

    /// How many turns the spiral has made from the middle where it passes a point of the
    /// layout: the ring the point lies on, and how far round that ring it is. Along the
    /// winding this only grows, and the end of a ring is level with the start of the next.
    pub fn turns(&self, x: f64, y: f64) -> f64 {
        let (x, y) = (x - self.cx, y - self.cy);
        if self.round {
            // Anticlockwise from the right, as seen on the flat spiral where y points down.
            let angle = (-y).atan2(x) / std::f64::consts::TAU;
            return x.hypot(y) + angle.rem_euclid(1.0);
        }
        let k = x.abs().max(y.abs());
        if k == 0.0 {
            return 0.0;
        }
        // Up the right side, leftwards along the top, down the left side, rightwards along the
        // bottom: the order of `spiral::index_of`.
        let along = if x == k && y < k {
            k - y
        } else if y == -k {
            2.0 * k + (k - x)
        } else if x == -k {
            4.0 * k + (y + k)
        } else {
            6.0 * k + (x + k)
        };
        k + along / (8.0 * k)
    }

    /// The height of the spiral above its rim at a point of the layout.
    pub fn height(&self, x: f64, y: f64) -> f64 {
        (self.turns_in_all() - self.turns(x, y)) * self.drop
    }

    /// The height of the middle above the rim.
    pub fn top(&self) -> f64 {
        self.turns_in_all() * self.drop
    }

    /// Whether the spiral has weights at a point of the layout, give or take a cell at the rim.
    pub fn covers(&self, x: f64, y: f64) -> bool {
        let (x, y) = (x - self.cx, y - self.cy);
        let reach = self.rings + if self.round { 1.0 } else { 0.5 };
        if self.round { x.hypot(y) < reach } else { x.abs().max(y.abs()) < reach }
    }
}

/// Where the weights are placed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum Arrangement {
    /// Every tensor in its own shape, grouped by block.
    #[default]
    Logical,
    /// One rectangle of all weights in the order they have in the file.
    Physical,
    /// One rectangle of all weights in order of value.
    Sorted,
    /// One square of all weights in the order of the file, wound outwards from the middle.
    Spiral,
    /// One disc of all weights in the order of the file, wound outwards from the middle.
    RoundSpiral,
    /// As [`Arrangement::Spiral`], from the end of the file: the last weight is in the middle.
    SpiralBack,
    /// As [`Arrangement::RoundSpiral`], from the end of the file.
    RoundSpiralBack,
    /// Every tensor in its own shape, one above the other in the order the data flows through
    /// them. Only drawn in 3D.
    Stacked,
    /// As [`Arrangement::Spiral`], climbing as it winds: the middle is the top of a stepped
    /// pyramid and the spiral runs down its sides. Only drawn in 3D.
    SpiralHelix,
    /// As [`Arrangement::RoundSpiral`], climbing as it winds: the middle is the tip of a cone
    /// and the spiral runs down around it. Only drawn in 3D.
    RoundHelix,
    /// As [`Arrangement::Physical`], cut into a ribbon that is coiled around a cylinder: a
    /// helix that starts at the top and winds downwards. Only drawn in 3D.
    Coil,
    /// As [`Arrangement::Physical`], wrapped around a sphere: the first weight of the file is at
    /// the top pole and the last at the bottom one. Only drawn in 3D.
    Sphere,
    /// The groups of the logical arrangement, the weights of each wound into a round spiral.
    BlockSpirals,
    /// As [`Arrangement::BlockSpirals`], grown into a plant: the largest disc is the base, and
    /// every other one is a tight helix around a stem that grows from its middle. Only drawn
    /// in 3D.
    Plant,
}

impl Arrangement {
    pub const ALL: [Arrangement; 14] = [
        Arrangement::Logical,
        Arrangement::Physical,
        Arrangement::Sorted,
        Arrangement::Spiral,
        Arrangement::RoundSpiral,
        Arrangement::SpiralBack,
        Arrangement::RoundSpiralBack,
        Arrangement::Stacked,
        Arrangement::SpiralHelix,
        Arrangement::RoundHelix,
        Arrangement::Coil,
        Arrangement::Sphere,
        Arrangement::BlockSpirals,
        Arrangement::Plant,
    ];

    /// The arrangement that a name given on the command line stands for.
    pub fn named(name: &str) -> Option<Arrangement> {
        Some(match name {
            "logical" => Arrangement::Logical,
            "physical" => Arrangement::Physical,
            "sorted" => Arrangement::Sorted,
            "spiral" | "square" => Arrangement::Spiral,
            "round" => Arrangement::RoundSpiral,
            "square-inverse" => Arrangement::SpiralBack,
            "round-inverse" => Arrangement::RoundSpiralBack,
            "stacked" => Arrangement::Stacked,
            "square-3d" => Arrangement::SpiralHelix,
            "round-3d" => Arrangement::RoundHelix,
            "helix" => Arrangement::Coil,
            "sphere" => Arrangement::Sphere,
            "block-spirals" => Arrangement::BlockSpirals,
            "plant" => Arrangement::Plant,
            _ => return None,
        })
    }

    /// Whether the arrangement has no flat view and is always drawn in 3D.
    pub fn only_3d(self) -> bool {
        matches!(
            self,
            Arrangement::Stacked
                | Arrangement::SpiralHelix
                | Arrangement::RoundHelix
                | Arrangement::Coil
                | Arrangement::Sphere
                | Arrangement::Plant
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Arrangement::Logical => "Logical",
            Arrangement::Physical => "Physical",
            Arrangement::Sorted => "Sorted by value",
            Arrangement::Spiral => "Square spiral",
            Arrangement::RoundSpiral => "Round spiral",
            Arrangement::SpiralBack => "Square spiral, inverse",
            Arrangement::RoundSpiralBack => "Round spiral, inverse",
            Arrangement::Stacked => "Stacked (3D)",
            Arrangement::SpiralHelix => "Square spiral (3D)",
            Arrangement::RoundHelix => "Round spiral (3D)",
            Arrangement::Coil => "Helix (3D)",
            Arrangement::Sphere => "Sphere (3D)",
            Arrangement::BlockSpirals => "Round spiral per block",
            Arrangement::Plant => "Plant (3D)",
        }
    }
}

impl Layout {
    /// The rectangle of a tensor, or of [`ALL`].
    pub fn rect(&self, tensor: u32) -> Option<Rect64> {
        if let Some(band) = self.disc(tensor) {
            return Some(band.rect);
        }
        match &self.all {
            Some((band, _)) if tensor >= WHOLE => Some(band.rect),
            _ => self.rects.get(tensor as usize).copied().flatten(),
        }
    }

    /// The bands of a tensor, or of [`ALL`].
    pub fn bands_of(&self, tensor: u32) -> &[Band] {
        if let Some(band) = self.disc(tensor) {
            return std::slice::from_ref(band);
        }
        match &self.all {
            Some((band, _)) if tensor >= WHOLE => std::slice::from_ref(band),
            _ => self.bands.get(tensor as usize).map_or(&[], Vec::as_slice),
        }
    }

    /// The square of the group that `tensor` stands for, where groups are wound into spirals.
    pub fn disc(&self, tensor: u32) -> Option<&Band> {
        self.discs.get(disc_of(tensor)?)?.as_ref()
    }

    /// Whether the tensors are stacked one above the other.
    pub fn stacked(&self) -> bool {
        !self.lift.is_empty()
    }

    /// Whether the arrangement has no flat view: it is only drawn in 3D.
    pub fn only_3d(&self) -> bool {
        self.stacked() || self.helix.is_some() || self.coil.is_some() || self.sphere.is_some() || self.plant.is_some()
    }

    /// How high a tensor floats; 0 where the tensors are not stacked.
    pub fn lift_of(&self, tensor: u32) -> f64 {
        self.lift.get(tensor as usize).copied().unwrap_or(0.0)
    }

    /// The height of the topmost tensor of the stack.
    pub fn top(&self) -> f64 {
        self.lift.iter().copied().fold(0.0, f64::max)
    }

    /// The row and column of one tensor under a world position.
    pub fn hit_in(&self, tensor: u32, x: f64, y: f64) -> Option<(u32, u64, u64)> {
        let band = self.bands_of(tensor).iter().find(|b| b.rect.contains(x, y))?;
        let row = band.row0 + ((y - band.rect.y) as u64).min(band.rows.saturating_sub(1));
        let col = ((x - band.rect.x) as u64).min((band.rect.w as u64).saturating_sub(1));
        Some((tensor, row, col))
    }

    /// The tensor under a world position.
    pub fn tensor_at(&self, x: f64, y: f64) -> Option<u32> {
        let group = self.groups.iter().find(|g| g.rect.contains(x, y))?;
        // Where every tensor is as wide as the group they are stacked in order.
        if self.wrap > 0 {
            let i = group.tensors.partition_point(|&t| self.rect(t).is_some_and(|r| r.bottom() <= y));
            return group.tensors.get(i).copied().filter(|&t| self.rect(t).is_some_and(|r| r.contains(x, y)));
        }
        group.tensors.iter().copied().find(|&t| self.rect(t).is_some_and(|r| r.contains(x, y)))
    }

    /// The tensor, row and column under a world position.
    pub fn hit(&self, x: f64, y: f64) -> Option<(u32, u64, u64)> {
        self.hit_in(self.tensor_at(x, y)?, x, y)
    }
}

/// Space between the bands of one tensor.
const BAND_GAP: f64 = 16.0;
/// Tensors taller than this many times their width are cut into bands.
const MAX_TALL: f64 = 4.0;
/// Band heights are multiples of this, so that band edges fall on texel edges at most levels.
const BAND_QUANTUM: u64 = 4096;

/// Rows per band and number of bands for a tensor of `rows × cols`.
pub fn banding(rows: u64, cols: u64) -> (u64, u64) {
    if cols == 0 || rows as f64 <= MAX_TALL * cols as f64 || rows <= BAND_QUANTUM {
        return (rows, 1);
    }
    // Aim for a roughly square block: n bands of `cols` wide, each `rows / n` tall.
    let n = (rows as f64 / cols as f64).sqrt().round().max(2.0);
    let per = ((rows as f64 / n).ceil() as u64).div_ceil(BAND_QUANTUM) * BAND_QUANTUM;
    (per, rows.div_ceil(per))
}

/// Space between tensors inside a group, and between groups.
const GAP: f64 = 48.0;
const GROUP_GAP: f64 = 640.0;
/// Target width : height of the whole canvas.
const ASPECT: f64 = 1.6;

/// Splits a tensor name into its block: the path up to and including the first purely numeric
/// segment. `model.layers.12.mlp.fc.weight` → `Some(("model.layers", 12))`.
pub fn block_of(name: &str) -> Option<(&str, u64)> {
    let mut pos = 0;
    for seg in name.split('.') {
        if !seg.is_empty() && seg.len() <= 9 && seg.bytes().all(|b| b.is_ascii_digit()) {
            let prefix = name[..pos].trim_end_matches('.');
            return Some((prefix, seg.parse().ok()?));
        }
        pos += seg.len() + 1;
    }
    None
}

/// Groups tensors by block and packs them: tensors without a block first, then each block as a
/// column, columns running left to right and wrapping into rows to keep the canvas compact.
pub fn layout(model: &Model) -> Layout {
    // Group membership, in order of first appearance of each block prefix, then block number.
    let mut prefixes: Vec<&str> = Vec::new();
    let mut keyed: Vec<((usize, u64), u32)> = Vec::new();
    for (i, t) in model.tensors.iter().enumerate() {
        if t.count == 0 {
            continue;
        }
        let key = match block_of(&t.name) {
            None => (0, 0),
            Some((prefix, n)) => {
                let p = prefixes.iter().position(|&x| x == prefix).unwrap_or_else(|| {
                    prefixes.push(prefix);
                    prefixes.len() - 1
                });
                (p + 1, n)
            }
        };
        keyed.push((key, i as u32));
    }
    keyed.sort_by_key(|&(k, i)| (k, i));

    let mut groups: Vec<Group> = Vec::new();
    let mut last_key = None;
    for (key, tensor) in keyed {
        if last_key != Some(key) {
            let label = if key.0 == 0 {
                "model".to_string()
            } else {
                let prefix = prefixes[key.0 - 1];
                if prefix.is_empty() { key.1.to_string() } else { format!("{prefix}.{}", key.1) }
            };
            groups.push(Group { label, tensors: Vec::new(), rect: Rect64::default() });
            last_key = Some(key);
        }
        groups.last_mut().unwrap().tensors.push(tensor);
    }

    // Pack each group at the origin: shelves of tensors, as wide as the widest tensor.
    let mut rects: Vec<Option<Rect64>> = vec![None; model.tensors.len()];
    let footprint = |t: u32| -> (f64, f64) {
        let m = &model.tensors[t as usize];
        let (per, n) = banding(m.rows, m.cols);
        (n as f64 * m.cols as f64 + (n - 1) as f64 * BAND_GAP, per as f64)
    };
    for g in &mut groups {
        let mut width = g.tensors.iter().map(|&t| footprint(t).0).fold(0.0, f64::max);
        if g.label == "model" {
            // Tensors outside the numbered blocks (embeddings, output head) are often the
            // largest in the file; let them sit side by side instead of in one tall column.
            let area: f64 = g.tensors.iter().map(|&t| footprint(t)).map(|(w, h)| w * h).sum();
            width = width.max(1.1 * (2.0 * area).sqrt());
        }
        let (mut x, mut y, mut shelf_h, mut used_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &t in &g.tensors {
            let (w, h) = footprint(t);
            if x > 0.0 && x + w > width {
                y += shelf_h + GAP;
                x = 0.0;
                shelf_h = 0.0;
            }
            rects[t as usize] = Some(Rect64 { x, y, w, h });
            used_w = used_w.max(x + w);
            x += w + GAP;
            shelf_h = shelf_h.max(h);
        }
        g.rect = Rect64 { x: 0.0, y: 0.0, w: used_w, h: y + shelf_h };
    }

    // Arrange the groups in rows: try every row width that some run of groups would need and
    // keep the one whose overall shape is closest to the target.
    let sizes: Vec<(f64, f64)> = groups.iter().map(|g| (g.rect.w, g.rect.h)).collect();
    let place = |row_w: f64| -> (Vec<(f64, f64)>, f64, f64) {
        let (mut x, mut y, mut row_h, mut max_x) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut pos = Vec::with_capacity(sizes.len());
        for &(w, h) in &sizes {
            if x > 0.0 && x + w > row_w {
                y += row_h + GROUP_GAP;
                x = 0.0;
                row_h = 0.0;
            }
            pos.push((x, y));
            max_x = max_x.max(x + w);
            x += w + GROUP_GAP;
            row_h = row_h.max(h);
        }
        (pos, max_x, y + row_h)
    };
    let mut candidates: Vec<f64> = Vec::new();
    let mut run = 0.0;
    for &(w, _) in &sizes {
        run += w;
        candidates.push(run + 1.0);
        run += GROUP_GAP;
    }
    let mut best: Option<(f64, Vec<(f64, f64)>)> = None;
    for row_w in candidates {
        let (pos, w, h) = place(row_w);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        let score = ((w / h) / ASPECT).ln().abs();
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            best = Some((score, pos));
        }
    }
    let positions = best.map(|(_, p)| p).unwrap_or_default();
    let mut bounds: Option<Rect64> = None;
    for (g, &(x, y)) in groups.iter_mut().zip(&positions) {
        g.rect.x = x;
        g.rect.y = y;
        for &t in &g.tensors {
            if let Some(r) = &mut rects[t as usize] {
                r.x += x;
                r.y += y;
            }
        }
        bounds = Some(bounds.map_or(g.rect, |b| b.union(&g.rect)));
    }

    let bands = rects
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let Some(r) = r else { return Vec::new() };
            let m = &model.tensors[i];
            let (per, n) = banding(m.rows, m.cols);
            (0..n)
                .map(|b| {
                    let row0 = b * per;
                    let rows = per.min(m.rows - row0);
                    let x = r.x + b as f64 * (m.cols as f64 + BAND_GAP);
                    Band { rect: Rect64 { x, y: r.y, w: m.cols as f64, h: rows as f64 }, row0, rows }
                })
                .collect()
        })
        .collect();
    Layout { rects, bands, groups, bounds: bounds.unwrap_or_default(), wrap: 0, all: None, ..Layout::default() }
}

/// The groups of the logical arrangement, each as one disc: its weights in the order of the
/// file, wound into a round spiral. The discs follow each other in rows; small ones are put
/// one under the other beside a large one.
fn block_spirals(model: &Model) -> Layout {
    let n = model.tensors.len();
    let mut groups = layout(model).groups;
    let sides: Vec<f64> = groups
        .iter()
        .map(|g| match Order::of(model, &g.tensors).total() {
            0 => 0.0,
            total => (2 * crate::pyramid::round::rings_for(total) + 1) as f64,
        })
        .collect();
    let area: f64 = sides.iter().map(|s| s * s).sum();
    let row_w = ((area * ASPECT).sqrt() * 1.15).max(sides.iter().copied().fold(0.0, f64::max));
    // Where the next column starts, the top of the row, its height, and in the column being
    // filled its width and how much of the height is taken.
    let (mut x, mut y, mut row_h, mut col_w, mut col_h) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut discs = vec![None; groups.len()];
    let mut bounds: Option<Rect64> = None;
    for (index, group) in groups.iter_mut().enumerate() {
        let side = sides[index];
        group.tensors = Vec::new();
        group.rect = Rect64::default();
        if side == 0.0 {
            continue;
        }
        let under = col_h > 0.0 && side <= col_w && col_h + GROUP_GAP + side <= row_h;
        if !under {
            if col_h > 0.0 {
                x += col_w + GROUP_GAP;
            }
            if x > 0.0 && x + side > row_w {
                (x, y, row_h) = (0.0, y + row_h + GROUP_GAP, 0.0);
            }
            (row_h, col_w, col_h) = (row_h.max(side), side, 0.0);
        }
        let top = if under { y + col_h + GROUP_GAP } else { y };
        col_h = top - y + side;
        let rect = Rect64 { x, y: top, w: side, h: side };
        discs[index] = Some(Band { rect, row0: 0, rows: side as u64 });
        group.tensors = vec![disc(index)];
        group.rect = rect;
        bounds = Some(bounds.map_or(rect, |b| b.union(&rect)));
    }
    Layout {
        rects: vec![None; n],
        bands: vec![Vec::new(); n],
        groups,
        bounds: bounds.unwrap_or_default(),
        discs,
        ..Layout::default()
    }
}

/// The discs of the groups grown into a plant: the largest is the base, and the others are
/// stems that start at its middle, the first upright and each next one bent over further to
/// another side, as the seeds of a sunflower are set.
fn plant(model: &Model) -> Layout {
    let mut out = block_spirals(model);
    let side = |d: &Option<Band>| d.map_or(0.0, |b| b.rect.w);
    let Some(base) = (0..out.discs.len()).rev().max_by(|&a, &b| side(&out.discs[a]).total_cmp(&side(&out.discs[b])))
    else {
        return out;
    };
    let Some(ground) = out.discs[base].map(|b| b.rect) else { return out };
    let count = out.discs.iter().flatten().count() - 1;
    // The ends of the stems are spread evenly over a cap of directions from the foot. The
    // end of an arc is seen from its start half as far from upright as it has turned.
    let cap = 1.0 - (PLANT_DROOP / 2.0).cos();
    let room = (std::f64::consts::TAU * cap / count.max(1) as f64).sqrt();
    let flare = (STEM_ROOM * room).min(STEM_FLARE);
    let mut grown = 0;
    let stems = (0..out.discs.len())
        .map(|index| {
            let rect = out.discs[index].filter(|_| index != base)?.rect;
            let tilt = (1.0 - (grown as f64 + 0.5) / count as f64 * cap).acos();
            let stem = Stem::new(
                rect.x + rect.w / 2.0,
                rect.y + rect.h / 2.0,
                (rect.w - 1.0) / 2.0,
                flare,
                grown as f64 * STEM_TURN,
                2.0 * tilt,
            );
            grown += 1;
            Some(stem)
        })
        .collect();
    out.plant = Some(Plant {
        base,
        cx: ground.x + ground.w / 2.0,
        cy: ground.y + ground.h / 2.0,
        radius: ground.w / 2.0,
        stems,
    });
    out
}

/// How many times taller than wide a stack of tensors is made, where there is room for it.
const STACK_ASPECT: f64 = 6.0;

/// Whether a tensor outside the numbered blocks comes before them: the embeddings do, and
/// what remains (the last normalization, the output head) comes after.
fn feeds_blocks(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    ["embd", "embed", "wte", "wpe", "token_types", "patch", "pos_"].iter().any(|part| name.contains(part))
}

/// The logical arrangement stood up: every tensor keeps its shape and is centred on one
/// vertical axis, with the embeddings at the bottom, the blocks above them in order, each with
/// its tensors in the order of the file, and the output head at the top.
fn stacked(model: &Model) -> Layout {
    let mut out = layout(model);
    let outside = |g: &Group| g.label == "model";
    let mut order: Vec<(usize, u32)> = Vec::new();
    for (index, group) in out.groups.iter().enumerate().filter(|(_, g)| outside(g)) {
        order.extend(
            group.tensors.iter().filter(|&&t| feeds_blocks(&model.tensors[t as usize].name)).map(|&t| (index, t)),
        );
    }
    for (index, group) in out.groups.iter().enumerate().filter(|(_, g)| !outside(g)) {
        order.extend(group.tensors.iter().map(|&t| (index, t)));
    }
    for (index, group) in out.groups.iter().enumerate().filter(|(_, g)| outside(g)) {
        let mut last: Vec<u32> =
            group.tensors.iter().copied().filter(|&t| !feeds_blocks(&model.tensors[t as usize].name)).collect();
        // The largest is the output head; the normalization before it lies under it.
        last.sort_by_key(|&t| model.tensors[t as usize].count);
        order.extend(last.into_iter().map(|t| (index, t)));
    }

    // A step that makes the whole stack a few times as tall as a tensor of the usual size is
    // wide, as it is usually drawn, but never so small that the tensors touch.
    let mut sizes: Vec<f64> = out.rects.iter().flatten().map(|r| r.w.max(r.h)).collect();
    sizes.sort_by(f64::total_cmp);
    let usual = sizes.get(sizes.len() / 2).copied().unwrap_or(1.0);
    let steps = order.len() as f64 + 1.5 * out.groups.len() as f64;
    out.lift_step = (STACK_ASPECT * usual / steps.max(1.0)).clamp(0.02 * usual, 0.14 * usual);
    out.lift = vec![0.0; model.tensors.len()];
    let (mut at, mut last_group) = (0.0, None);
    for &(group, tensor) in &order {
        // Blocks are kept further apart than the tensors of one block.
        if last_group.is_some_and(|g| g != group) {
            at += 1.5 * out.lift_step;
        }
        last_group = Some(group);
        out.lift[tensor as usize] = at;
        at += out.lift_step;
    }

    // Centre every tensor on the axis.
    let mut bounds: Option<Rect64> = None;
    for (rect, bands) in out.rects.iter_mut().zip(&mut out.bands) {
        let Some(rect) = rect else { continue };
        let (dx, dy) = (-rect.x - rect.w / 2.0, -rect.y - rect.h / 2.0);
        (rect.x, rect.y) = (rect.x + dx, rect.y + dy);
        for band in bands {
            (band.rect.x, band.rect.y) = (band.rect.x + dx, band.rect.y + dy);
        }
        bounds = Some(bounds.map_or(*rect, |b| b.union(rect)));
    }
    for group in &mut out.groups {
        let mut rects = group.tensors.iter().filter_map(|&t| out.rects[t as usize]);
        if let Some(first) = rects.next() {
            group.rect = rects.fold(first, |a, r| a.union(&r));
        }
    }
    out.bounds = bounds.unwrap_or_default();
    out
}

/// The width of one rectangle that holds `total` weights: a multiple of three, so that RGB
/// triples fill it.
fn width_for(total: u64) -> u64 {
    ((total as f64 * ASPECT).sqrt().ceil() as u64).div_ceil(3).max(1) * 3
}

/// The parts of a band that lies at whole rows of the layout, cut at every multiple of `every`
/// rows of the layout.
fn cut(band: &Band, every: u64) -> Vec<Band> {
    let (top, every) = (band.rect.y as u64, every.max(1));
    let mut out = Vec::new();
    let mut done = 0;
    while done < band.rows {
        let rows = (every - (top + done) % every).min(band.rows - done);
        let rect = Rect64 { y: (top + done) as f64, h: rows as f64, ..band.rect };
        out.push(Band { rect, row0: band.row0 + done, rows });
        done += rows;
    }
    out
}

/// Lays the model out in one of the arrangements.
pub fn arrange(model: &Model, arrangement: Arrangement) -> Layout {
    let n = model.tensors.len();
    match arrangement {
        Arrangement::Logical => layout(model),
        Arrangement::Stacked => stacked(model),
        Arrangement::BlockSpirals => block_spirals(model),
        Arrangement::Plant => plant(model),
        Arrangement::Physical | Arrangement::Coil | Arrangement::Sphere => {
            // In the order of the file. Every tensor starts a new row, so the last row of
            // each is only partly filled.
            let mut order: Vec<u32> = (0..n as u32).filter(|&t| model.tensors[t as usize].count > 0).collect();
            order.sort_by_key(|&t| (model.tensors[t as usize].file, model.tensors[t as usize].offset));
            let total: u64 = order.iter().map(|&t| model.tensors[t as usize].count).sum();
            let width = width_for(total).min(u32::MAX as u64 / 3 * 3);
            let mut out =
                Layout { rects: vec![None; n], bands: vec![Vec::new(); n], wrap: width as u32, ..Layout::default() };
            let mut y = 0u64;
            for &t in &order {
                let rows = model.tensors[t as usize].count.div_ceil(width);
                let rect = Rect64 { x: 0.0, y: y as f64, w: width as f64, h: rows as f64 };
                out.rects[t as usize] = Some(rect);
                out.bands[t as usize] = vec![Band { rect, row0: 0, rows }];
                y += rows;
            }
            out.bounds = Rect64 { x: 0.0, y: 0.0, w: width as f64, h: y as f64 };
            let mut label = "all tensors, in file order";
            if arrangement == Arrangement::Coil {
                // The same rectangle and the same tiles, with every tensor cut where the
                // ribbon is, so that each of its bands lies on one stretch of the ribbon.
                let coil = Coil::new(width, y);
                for bands in &mut out.bands {
                    *bands = bands.iter().flat_map(|b| cut(b, coil.band as u64)).collect();
                }
                out.coil = Some(coil);
                label = "all tensors, in a helix";
            }
            if arrangement == Arrangement::Sphere {
                // The same rectangle and the same tiles again: only where they are drawn differs.
                out.sphere = Some(Sphere::new(width, y));
                label = "all tensors, on a sphere";
            }
            out.groups = vec![Group { label: label.into(), tensors: order, rect: out.bounds }];
            out
        }
        Arrangement::Sorted => {
            let total: u64 = model.tensors.iter().filter(|t| t.drawable()).map(|t| t.count).sum();
            let width = width_for(total).min(u32::MAX as u64 / 3 * 3);
            let rows = total.div_ceil(width);
            let rect = Rect64 { x: 0.0, y: 0.0, w: width as f64, h: rows as f64 };
            Layout {
                rects: vec![None; n],
                bands: vec![Vec::new(); n],
                groups: vec![Group { label: "all weights, sorted by value".into(), tensors: vec![ALL], rect }],
                bounds: rect,
                wrap: 0,
                all: Some((Band { rect, row0: 0, rows }, width as u32)),
                ..Layout::default()
            }
        }
        Arrangement::Spiral
        | Arrangement::RoundSpiral
        | Arrangement::SpiralBack
        | Arrangement::RoundSpiralBack
        | Arrangement::SpiralHelix
        | Arrangement::RoundHelix => {
            use Arrangement::{RoundHelix, RoundSpiral, RoundSpiralBack, SpiralHelix};
            let order = Order::new(model);
            let round = matches!(arrangement, RoundSpiral | RoundSpiralBack | RoundHelix);
            let rings = if round { crate::pyramid::round::rings_for(order.total()) } else { order.rings() };
            let side = (2 * rings + 1).min(u32::MAX as u64);
            // The helixes are the spirals from the start of the file, drawn another way.
            let (label, tensor) = match arrangement {
                Arrangement::Spiral | SpiralHelix => ("all weights, in a square spiral", SPIRAL),
                RoundSpiral | RoundHelix => ("all weights, in a round spiral", ROUND),
                Arrangement::SpiralBack => ("all weights, in a square spiral from the end", SPIRAL_BACK),
                _ => ("all weights, in a round spiral from the end", ROUND_BACK),
            };
            let rect = Rect64 { x: 0.0, y: 0.0, w: side as f64, h: side as f64 };
            Layout {
                rects: vec![None; n],
                bands: vec![Vec::new(); n],
                groups: vec![Group { label: label.into(), tensors: vec![tensor], rect }],
                bounds: rect,
                wrap: 0,
                all: Some((Band { rect, row0: 0, rows: side }, side as u32)),
                helix: matches!(arrangement, SpiralHelix | RoundHelix).then(|| Helix::new(round, &rect, rings)),
                ..Layout::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::{DType, TensorMeta};

    #[test]
    fn physical_and_sorted_are_one_rectangle() {
        use crate::source::{DType, TensorMeta};
        let t =
            |name: &str, shape: &[u64], offset| TensorMeta::new(name.into(), shape.to_vec(), DType::F32, 0, offset, 0);
        // Out of file order on purpose.
        let tensors = vec![t("b", &[100, 30], 4000), t("a", &[1000], 0)];
        let model = Model { files: vec![], tensors, metadata: vec![], format: "test" };
        let p = arrange(&model, Arrangement::Physical);
        let w = p.wrap as u64;
        assert_eq!((w % 3, p.groups[0].tensors.clone()), (0, vec![1, 0]));
        let (a, b) = (p.rect(1).unwrap(), p.rect(0).unwrap());
        assert_eq!((a.y, a.h, b.y, b.h), (0.0, 1000u64.div_ceil(w) as f64, a.h, 3000u64.div_ceil(w) as f64));
        assert_eq!(p.tensor_at(1.0, a.h + 0.5), Some(0));
        assert_eq!(p.hit(2.0, 1.5), Some((1, 1, 2)));

        let s = arrange(&model, Arrangement::Sorted);
        let (band, width) = s.all.unwrap();
        assert_eq!(band.rows, 4000u64.div_ceil(width as u64));
        assert_eq!(s.tensor_at(1.0, 1.0), Some(ALL));
        assert_eq!(s.bands_of(ALL).len(), 1);
        assert!(s.rect(0).is_none() && s.bands_of(0).is_empty());

        // 4000 weights need 32 rings; the middle of the square is the first weight of "a".
        let s = arrange(&model, Arrangement::Spiral);
        let order = Order::new(&model);
        assert_eq!((order.tensors.clone(), order.total(), order.side()), (vec![1, 0], 4000, 65));
        assert_eq!(s.hit(32.5, 32.5), Some((SPIRAL, 32, 32)));
        assert_eq!((order.at(32, 32), order.at(32, 33), order.at(31, 33)), (Some((1, 0)), Some((1, 1)), Some((1, 2))));
        // The outermost ring is only partly filled: it ends on its way up the right side.
        assert_eq!(order.at(63, 64), Some((0, 2969)));
        assert_eq!(order.at(0, 0), None);

        // A disc of 4000 weights has 35 rings; it is drawn in a square of 71.
        let s = arrange(&model, Arrangement::RoundSpiral);
        assert_eq!(s.bounds.w, 71.0);
        assert_eq!(s.hit(35.5, 35.5), Some((ROUND, 35, 35)));
        assert!(s.rect(ROUND).is_some() && s.rect(0).is_none());
        // From the end of the file the squares are the same.
        assert_eq!(arrange(&model, Arrangement::SpiralBack).hit(32.5, 32.5), Some((SPIRAL_BACK, 32, 32)));
        assert_eq!(arrange(&model, Arrangement::RoundSpiralBack).hit(35.5, 35.5), Some((ROUND_BACK, 35, 35)));
    }

    #[test]
    fn helixes_are_the_spirals_stood_up() {
        let t =
            |name: &str, shape: &[u64], offset| TensorMeta::new(name.into(), shape.to_vec(), DType::F32, 0, offset, 0);
        let model = Model {
            files: vec![],
            tensors: vec![t("a", &[1000], 0), t("b", &[100, 30], 4000)],
            metadata: vec![],
            format: "test",
        };
        for (helix, flat, tensor) in [
            (Arrangement::SpiralHelix, Arrangement::Spiral, SPIRAL),
            (Arrangement::RoundHelix, Arrangement::RoundSpiral, ROUND),
        ] {
            // The same square of the same weights, so the same tiles; only the helix climbs.
            let (h, f) = (arrange(&model, helix), arrange(&model, flat));
            assert_eq!((h.bounds, h.all, h.groups[0].tensors.clone()), (f.bounds, f.all, vec![tensor]));
            assert!(h.only_3d() && !h.stacked() && !f.only_3d() && f.helix.is_none());
            let shape = h.helix.unwrap();
            assert_eq!(
                (shape.round, shape.cx, shape.cy),
                (helix == Arrangement::RoundHelix, h.bounds.w / 2.0, h.bounds.h / 2.0)
            );
            // The middle is the top, the rim is the ground, and it is a little less tall than wide.
            assert_eq!(shape.height(shape.cx, shape.cy), shape.top());
            assert!((shape.top() - HELIX_ASPECT * h.bounds.w).abs() < 1e-9);
            for (x, y) in [(0.0, 0.0), (h.bounds.w, 0.0), (0.5, h.bounds.h / 2.0), (h.bounds.w / 2.0, h.bounds.h)] {
                let up = shape.height(x, y);
                assert!((0.0..2.0 * shape.drop).contains(&up) || (shape.round && up < 0.0), "{up}");
            }
            assert!(shape.covers(shape.cx + 3.0, shape.cy - 2.0) && !shape.covers(-1.0, shape.cy));
        }
        assert!(!arrange(&model, Arrangement::RoundHelix).helix.unwrap().covers(1.0, 1.0));
    }

    #[test]
    fn a_helix_descends_along_the_winding() {
        use crate::pyramid::round::Round;
        use crate::pyramid::spiral::index_of;
        let k = 9i64;
        let side = (2 * k + 1) as f64;
        let rect = Rect64 { x: 0.0, y: 0.0, w: side, h: side };
        let centre = |x: i64, y: i64| ((x + k) as f64 + 0.5, (y + k) as f64 + 0.5);

        // Square: every weight lies a little lower than the one before it, a whole ring lower
        // than the one a ring further in, and the last one of the square is the lowest.
        let square = Helix::new(false, &rect, k as u64);
        let mut turns = vec![0.0; (side * side) as usize];
        for y in -k..=k {
            for x in -k..=k {
                let (wx, wy) = centre(x, y);
                turns[index_of(x, y) as usize] = square.turns(wx, wy);
            }
        }
        assert_eq!((turns[0], turns[1], turns[8], turns[9]), (0.0, 1.125, 2.0, 2.0625));
        for pair in turns[1..].windows(2) {
            assert!(pair[1] > pair[0] && pair[1] - pair[0] <= 0.125 + 1e-12, "{pair:?}");
        }
        assert_eq!(turns.last().copied(), Some(k as f64 + 1.0));
        let (ax, ay) = centre(4, 0);
        let (bx, by) = centre(5, 0);
        assert!((square.height(ax, ay) - square.height(bx, by) - square.drop).abs() < 1e-9);
        assert!(square.height(side, side) >= 0.0 && square.height(side, side) < square.drop);

        // Round: ring after ring lower, and round a ring one turn's worth lower at most.
        let disc = Round::new(1000);
        let round = Helix::new(
            true,
            &Rect64 { x: 0.0, y: 0.0, w: disc.side() as f64, h: disc.side() as f64 },
            disc.rings as u64,
        );
        let r = disc.rings;
        let mut cells = vec![(0.0, 0.0); disc.cells() as usize];
        for y in -r..=r {
            for x in -r..=r {
                if let Some(i) = disc.index_of(x, y) {
                    cells[i as usize] =
                        ((x * x + y * y) as f64, round.turns((x + r) as f64 + 0.5, (y + r) as f64 + 0.5));
                }
            }
        }
        assert_eq!(cells[0].1, 0.0);
        for pair in cells[1..].windows(2) {
            let ((da, a), (db, b)) = (pair[0], pair[1]);
            // Within a ring the cells are not all equally far from the middle.
            assert!((b - a).abs() < 1.5, "{pair:?}");
            if db.sqrt().floor() > da.sqrt().floor() {
                assert!((b - a).abs() < 1.0, "{pair:?}");
            }
        }
        // Straight to the right of the middle a ring begins; just below that line it ends.
        assert!((round.turns(round.cx + 5.0, round.cy) - 5.0).abs() < 1e-9);
        assert!((round.turns(round.cx + 5.0, round.cy + 1e-6) - 6.0).abs() < 1e-3);
        assert!((round.turns(round.cx, round.cy - 5.0) - 5.25).abs() < 1e-9);
    }

    #[test]
    fn a_coil_is_the_rectangle_of_all_tensors_cut_into_a_ribbon() {
        let model = model(&[
            ("a.weight", [300, 100]),
            ("a.bias", [1, 100]),
            ("b.weight", [500, 100]),
            ("b.bias", [1, 7]),
            ("c.weight", [200, 100]),
        ]);
        let (flat, coiled) = (arrange(&model, Arrangement::Physical), arrange(&model, Arrangement::Coil));
        let coil = coiled.coil.unwrap();
        // The same rectangle of the same tensors at the same width, so the same tiles.
        assert_eq!((coiled.wrap, coiled.bounds, &coiled.rects), (flat.wrap, flat.bounds, &flat.rects));
        assert_eq!(coiled.groups[0].tensors, flat.groups[0].tensors);
        assert!(coiled.only_3d() && !coiled.stacked() && coiled.helix.is_none() && flat.coil.is_none());
        assert_eq!((coil.row, coil.bands), (flat.bounds.w, (flat.bounds.h / coil.band).ceil()));
        assert!(coil.band >= 2.0 && coil.band.fract() == 0.0 && coil.bands >= 8.0, "{coil:?}");

        // Every tensor keeps all its rows, in order, and none of its bands crosses a cut.
        for (t, bands) in coiled.bands.iter().enumerate() {
            let whole = flat.bands[t][0];
            assert_eq!(bands.iter().map(|b| b.rows).sum::<u64>(), whole.rows);
            let mut row = 0;
            for b in bands {
                assert_eq!((b.row0, b.rect.y, b.rect.h), (row, whole.rect.y + row as f64, b.rows as f64));
                assert_eq!((b.rect.y / coil.band).floor(), ((b.rect.bottom() - 1.0) / coil.band).floor());
                row += b.rows;
            }
        }
        assert!(coiled.bands[2].len() > 1);
        // Pointing at the rectangle finds the same weights as in the flat arrangement.
        for (x, y) in [(0.5, 0.5), (17.5, coil.band + 0.5), (3.5, flat.bounds.h - 0.5), (60.5, 3.0 * coil.band - 0.5)] {
            assert_eq!(coiled.hit(x, y), flat.hit(x, y), "{x} {y}");
        }

        // The shape: about the wanted number of turns, taller than wide, and with room
        // between the turns that the spacing stretches.
        let turns = coil.length() / (std::f64::consts::TAU * coil.radius);
        assert!((8.0..=20.0).contains(&turns), "{turns}");
        let shape = coil.height(1.0) / (2.0 * coil.radius);
        assert!((1.8..=2.8).contains(&shape), "{shape}");
        assert_eq!(coil.pitch(1.0), 1.5 * coil.band);
        assert!(coil.pitch(0.25) > coil.band && coil.pitch(4.0) == 3.0 * coil.band);
        assert!((coil.drop(std::f64::consts::TAU * coil.radius, 2.0) - coil.pitch(2.0)).abs() < 1e-9);
    }

    #[test]
    fn a_place_on_the_coil_is_a_place_in_the_rectangle() {
        let coil = Coil::new(600, 400);
        assert!(coil.bands > 2.0);
        // Along the ribbon one band follows the other; across it are the rows of the band.
        assert_eq!(coil.ribbon(5.0, 0.0), (5.0, 0.0));
        assert_eq!(coil.ribbon(5.0, coil.band + 2.5), (605.0, 2.5));
        assert_eq!(coil.ribbon(599.5, 2.0 * coil.band - 0.5), (1199.5, coil.band - 0.5));
        for (x, y) in [(0.0, 0.0), (12.25, 7.5), (599.0, 399.5), (300.0, coil.band), (1.0, 3.0 * coil.band - 0.25)] {
            let (along, across) = coil.ribbon(x, y);
            assert!((0.0..coil.length()).contains(&along) && (0.0..coil.band).contains(&across));
            let back = coil.flat(along, across);
            assert!((back.0 - x).abs() < 1e-9 && (back.1 - y).abs() < 1e-9, "{back:?}");
        }
        // Around the cylinder and down it: the place on the ribbon, turn after turn.
        let around = std::f64::consts::TAU * coil.radius;
        for spacing in [0.25, 1.0, 3.0] {
            for (along, across) in
                [(0.0, 0.0), (10.0, 3.5), (2.6 * around, coil.band - 0.01), (coil.length() - 1.0, 1.0)]
            {
                let angle = along / coil.radius;
                let depth = coil.drop(along, spacing) + across;
                let found = coil.at(angle, depth, spacing).unwrap();
                assert!((found.0 - along).abs() < 1e-6 && (found.1 - across).abs() < 1e-6, "{found:?}");
                // Just below the ribbon is the space before the next turn.
                assert_eq!(coil.at(angle, coil.drop(along, spacing) + coil.band + 0.01, spacing), None);
            }
            // Above the start and below the end there is nothing.
            assert_eq!(coil.at(1.0, 0.0, spacing), None);
            assert_eq!(coil.at(0.5, coil.height(spacing) + coil.pitch(spacing), spacing), None);
        }
    }

    #[test]
    fn a_sphere_is_the_rectangle_of_all_tensors_wrapped_around_it() {
        let model =
            model(&[("a.weight", [300, 100]), ("a.bias", [1, 100]), ("b.weight", [500, 100]), ("b.bias", [1, 7])]);
        let (flat, round) = (arrange(&model, Arrangement::Physical), arrange(&model, Arrangement::Sphere));
        let sphere = round.sphere.unwrap();
        // The same rectangle of the same tensors at the same width, so the same tiles, uncut.
        assert_eq!((round.wrap, round.bounds, &round.rects), (flat.wrap, flat.bounds, &flat.rects));
        assert_eq!((&round.bands, &round.groups[0].tensors), (&flat.bands, &flat.groups[0].tensors));
        assert_eq!(round.groups[0].label, "all tensors, on a sphere");
        assert!(round.only_3d() && !round.stacked() && round.helix.is_none() && round.coil.is_none());
        assert!(flat.sphere.is_none() && arrange(&model, Arrangement::Coil).sphere.is_none());
        assert_eq!((sphere.width, sphere.rows), (flat.bounds.w, flat.bounds.h));
        // As much surface as the rectangle has area: one unit for every weight.
        let surface = 4.0 * std::f64::consts::PI * sphere.radius * sphere.radius;
        assert!((surface - flat.bounds.w * flat.bounds.h).abs() < 1e-6 * surface);
        // Pointing at the sphere finds the same weights as in the flat arrangement.
        for (x, y) in [(0.5, 0.5), (17.5, 40.5), (3.5, flat.bounds.h - 0.5), (flat.bounds.w - 0.5, 200.5)] {
            let back = sphere.flat(sphere.at(x, y));
            assert_eq!(round.hit(back.0, back.1), flat.hit(x, y), "{x} {y}");
        }
    }

    #[test]
    fn a_place_on_the_sphere_is_a_place_in_the_rectangle() {
        let sphere = Sphere::new(600, 400);
        let r = sphere.radius;
        let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-9 * r);
        // The first row is the top pole and the end of the last one the bottom pole; halfway
        // down is the equator, which the rectangle goes round once, a quarter at a time.
        assert!(near(sphere.at(123.0, 0.0), [0.0, r, 0.0]) && near(sphere.at(7.0, 400.0), [0.0, -r, 0.0]));
        assert!(near(sphere.at(0.0, 200.0), [0.0, 0.0, r]) && near(sphere.at(150.0, 200.0), [r, 0.0, 0.0]));
        assert!(near(sphere.at(300.0, 200.0), [0.0, 0.0, -r]) && near(sphere.at(600.0, 200.0), sphere.at(0.0, 200.0)));
        // Equal steps down the rectangle are equal steps down the axis.
        assert!(
            (sphere.at(40.0, 100.0)[1] - r / 2.0).abs() < 1e-9 && (sphere.at(40.0, 300.0)[1] + r / 2.0).abs() < 1e-9
        );
        // There and back, also from further out than the surface or from inside it.
        for (x, y) in [(0.25, 0.5), (12.25, 7.5), (599.5, 399.5), (300.0, 200.0), (1.0, 399.99), (450.5, 0.01)] {
            let at = sphere.at(x, y);
            assert!((at.iter().map(|p| p * p).sum::<f64>().sqrt() - r).abs() < 1e-9 * r);
            for scale in [1.0, 0.3, 2.5] {
                let back = sphere.flat(at.map(|p| p * scale));
                assert!((back.0 - x).abs() < 1e-6 && (back.1 - y).abs() < 1e-6, "{back:?}");
            }
        }
        // The poles and the seam are still inside the rectangle.
        for point in [[0.0, r, 0.0], [0.0, -r, 0.0], [-1e-12, 0.0, r], [0.0, 0.0, 0.0]] {
            let (x, y) = sphere.flat(point);
            assert!((0.0..600.0).contains(&x) && (0.0..400.0).contains(&y), "{x} {y}");
        }
    }

    #[test]
    fn every_weight_has_the_same_share_of_a_sphere() {
        let sphere = Sphere::new(900, 500);
        // The area of the patch of one weight, from the two edges that meet at its corner.
        let patch = |x: f64, y: f64| {
            let e = 1e-3;
            let (o, a, b) = (sphere.at(x, y), sphere.at(x + e, y), sphere.at(x, y + e));
            let (u, v): ([f64; 3], [f64; 3]) =
                (std::array::from_fn(|i| a[i] - o[i]), std::array::from_fn(|i| b[i] - o[i]));
            let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            c.iter().map(|p| p * p).sum::<f64>().sqrt() / (e * e)
        };
        for (x, y) in [(0.0, 250.0), (400.0, 250.0), (10.0, 20.0), (899.0, 480.0), (333.0, 3.0), (600.0, 497.0)] {
            assert!((patch(x, y) - 1.0).abs() < 1e-3, "{x} {y}: {}", patch(x, y));
        }
    }

    #[test]
    fn arrangements_have_names() {
        let names = [
            "logical",
            "physical",
            "sorted",
            "square",
            "round",
            "square-inverse",
            "round-inverse",
            "stacked",
            "square-3d",
            "round-3d",
            "helix",
            "sphere",
            "block-spirals",
            "plant",
        ];
        let found: Vec<Arrangement> = names.iter().filter_map(|n| Arrangement::named(n)).collect();
        assert_eq!(found, Arrangement::ALL);
        assert_eq!((Arrangement::named("spiral"), Arrangement::named("coil")), (Some(Arrangement::Spiral), None));
        assert_eq!(Arrangement::Coil.label(), "Helix (3D)");
        assert_eq!((Arrangement::Sphere.label(), Arrangement::named("ball")), ("Sphere (3D)", None));
        assert_eq!(Arrangement::SpiralHelix.label(), "Square spiral (3D)");
        assert_eq!(Arrangement::RoundHelix.label(), "Round spiral (3D)");
        let only_3d: Vec<Arrangement> = Arrangement::ALL.into_iter().filter(|a| a.only_3d()).collect();
        assert_eq!(
            only_3d,
            [
                Arrangement::Stacked,
                Arrangement::SpiralHelix,
                Arrangement::RoundHelix,
                Arrangement::Coil,
                Arrangement::Sphere,
                Arrangement::Plant
            ]
        );
        let mut labels: Vec<&str> = Arrangement::ALL.iter().map(|a| a.label()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), Arrangement::ALL.len());
    }

    #[test]
    fn block_names() {
        assert_eq!(block_of("blk.3.attn_q.weight"), Some(("blk", 3)));
        assert_eq!(block_of("model.layers.12.mlp.fc.weight"), Some(("model.layers", 12)));
        assert_eq!(block_of("h.0.ln_1.bias"), Some(("h", 0)));
        assert_eq!(block_of("7.weight"), Some(("", 7)));
        assert_eq!(block_of("token_embd.weight"), None);
        assert_eq!(block_of("layer1x.weight"), None);
    }

    #[test]
    fn groups_wound_into_discs() {
        let model = model(&[
            ("token_embd.weight", [1000, 64]),
            ("blk.0.attn_q.weight", [64, 64]),
            ("blk.0.ffn_up.weight", [128, 64]),
            ("blk.1.attn_q.weight", [64, 64]),
        ]);
        let logical = arrange(&model, Arrangement::Logical);
        let s = arrange(&model, Arrangement::BlockSpirals);
        // One disc per group, in the same order, named by a number of its own.
        assert_eq!(s.groups.len(), logical.groups.len());
        for (index, (group, was)) in s.groups.iter().zip(&logical.groups).enumerate() {
            assert_eq!((group.label.as_str(), &group.tensors), (was.label.as_str(), &vec![disc(index)]));
            let total: u64 = was.tensors.iter().map(|&t| model.tensors[t as usize].count).sum();
            let side = (2 * crate::pyramid::round::rings_for(total) + 1) as f64;
            let r = s.rect(disc(index)).unwrap();
            assert_eq!((r.w, r.h, group.rect), (side, side, r));
            assert_eq!(s.hit(r.x + 0.5, r.y + 0.5), Some((disc(index), 0, 0)));
            assert_eq!(s.bands_of(disc(index)).len(), 1);
        }
        // No two overlap, and no tensor has a rectangle of its own.
        let rects: Vec<Rect64> = s.groups.iter().map(|g| g.rect).collect();
        for (i, a) in rects.iter().enumerate() {
            assert!(rects[i + 1..].iter().all(|b| !a.intersects(b)), "{rects:?}");
        }
        assert!(s.rect(0).is_none() && s.rect(disc(9)).is_none() && s.rect(ALL).is_none());
    }

    #[test]
    fn a_plant_is_the_largest_disc_and_a_stem_for_every_other() {
        let mut names = vec![("token_embd.weight".to_string(), [2000, 64])];
        names.extend((0..12).map(|b| (format!("blk.{b}.attn_q.weight"), [64 + 8 * b, 64])));
        let names: Vec<(&str, [u64; 2])> = names.iter().map(|(n, s)| (n.as_str(), *s)).collect();
        let model = model(&names);
        let (flat, grown) = (arrange(&model, Arrangement::BlockSpirals), arrange(&model, Arrangement::Plant));
        // The same discs at the same places, so the same tiles.
        assert_eq!((&grown.discs, grown.bounds, grown.groups.len()), (&flat.discs, flat.bounds, 13));
        assert!(grown.only_3d() && flat.plant.is_none() && !flat.only_3d());
        assert_eq!((Arrangement::Plant.label(), Arrangement::named("plant")), ("Plant (3D)", Some(Arrangement::Plant)));
        let plant = grown.plant.as_ref().unwrap();
        // The embedding is the largest: it is the base, and the stems start at its middle.
        let ground = grown.rect(disc(0)).unwrap();
        assert_eq!((plant.base, plant.radius), (0, ground.w / 2.0));
        assert_eq!((plant.cx, plant.cy), (ground.x + ground.w / 2.0, ground.y + ground.h / 2.0));
        assert!(plant.stem(0).is_none() && plant.stem(13).is_none());
        let stems: Vec<Stem> = (1..13).map(|g| *plant.stem(g).unwrap()).collect();
        for (group, stem) in stems.iter().enumerate() {
            let r = grown.rect(disc(group + 1)).unwrap();
            assert_eq!((stem.cx, stem.cy, stem.turns), (r.x + r.w / 2.0, r.y + r.h / 2.0, r.w / 2.0 + 1.0));
            // As much surface as the disc has area.
            let surface = std::f64::consts::TAU * stem.width * stem.length / 3.0;
            let rings = (r.w - 1.0) / 2.0;
            assert!((surface - std::f64::consts::PI * rings * rings).abs() < 1e-9 * surface.max(1.0));
            assert!(stem.width <= STEM_FLARE * stem.length + 1e-9);
        }
        // Each bends over further than the one before, to another side, the last past level.
        assert!(stems.windows(2).all(|w| w[0].bend < w[1].bend && w[0].lean != w[1].lean));
        assert!(stems[0].bend < 0.5 && stems[11].bend > std::f64::consts::FRAC_PI_2 && stems[11].bend < PLANT_DROOP);
        // The ends of no two stems run into each other, and none comes down to the ground.
        let ends: Vec<[f64; 3]> = stems.iter().map(|s| s.axis(1.0, 1.0)[0]).collect();
        for (i, a) in ends.iter().enumerate() {
            assert!(a[1] > stems[i].width, "{a:?}");
            for (j, b) in ends.iter().enumerate().skip(i + 1) {
                let apart = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
                assert!(apart > stems[i].width + stems[j].width, "{i} {j}: {apart}");
            }
        }
        let (wide, high) = plant.reach(1.0);
        assert!(ends.iter().all(|e| e[0].hypot(e[2]) < wide && e[1] < high));
        // The base is a slice off the top of a sphere as large as its disc: the middle is the
        // top, where the stems start, and the rim is a ring below it.
        let ball = plant.radius;
        let far = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt();
        assert_eq!(plant.ground(0.0, 0.0, 0.0), [0.0; 3]);
        for (x, y) in [(ball, 0.0), (0.0, -ball), (0.6 * ball, 0.8 * ball)] {
            let rim = plant.ground(x, y, 0.0);
            assert!(
                (rim[1] + plant.depth()).abs() < 1e-9 && (rim[0].hypot(rim[2]) - 0.75f64.sqrt() * ball).abs() < 1e-9
            );
        }
        assert!(wide >= 0.75f64.sqrt() * ball);
        for (x, y) in [(3.5, -2.25), (0.3 * ball, 0.4 * ball), (-0.7 * ball, 0.1 * ball), (0.0, 0.99 * ball)] {
            // On the sphere, and found again from where it is; what stands out is further out.
            let at = plant.ground(x, y, 0.0);
            assert!((far(at, [0.0, -ball, 0.0]) - ball).abs() < 1e-9 * ball);
            assert!((far(plant.ground(x, y, 2.0), [0.0, -ball, 0.0]) - ball - 2.0).abs() < 1e-9 * ball);
            let back = plant.flat(at).unwrap();
            assert!((back.0 - x).abs() < 1e-6 && (back.1 - y).abs() < 1e-6, "{back:?}");
            // Every weight has the same share of it as of the disc.
            let e = 1e-3;
            let (a, b) = (plant.ground(x + e, y, 0.0), plant.ground(x, y + e, 0.0));
            let (u, v): ([f64; 3], [f64; 3]) =
                (std::array::from_fn(|i| a[i] - at[i]), std::array::from_fn(|i| b[i] - at[i]));
            let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            assert!((c.iter().map(|p| p * p).sum::<f64>().sqrt() / (e * e) - 1.0).abs() < 1e-2, "{x} {y}");
        }
        assert_eq!((plant.flat([0.0, 1.0, 0.0]), plant.flat([0.0, -0.6 * ball, 0.0])), (None, None));
        assert!(plant.reach(2.0).1 > 1.9 * high - stems[0].width);
        // A model of one group is only a base.
        let alone = arrange(&super::tests::model(&[("token_embd.weight", [100, 64])]), Arrangement::Plant);
        assert_eq!(alone.plant.as_ref().map(|p| (p.base, p.stems.clone())), Some((0, vec![None])));
    }

    #[test]
    fn a_place_on_a_stem_is_a_place_on_its_disc() {
        let stem = Stem::new(500.0, 700.0, 200.0, 0.15, 2.0, 1.3);
        let far = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt();
        // The root is the middle of the base, and the stem starts upright.
        let [root, bent, level] = stem.axis(0.0, 1.0);
        assert!(far(root, [0.0; 3]) < 1e-9 && far(bent, [2f64.cos(), 0.0, 2f64.sin()]) < 1e-9);
        assert!(far(level, [-(2f64.sin()), 0.0, 2f64.cos()]) < 1e-9);
        // It is as long as it says, however it is stretched, and bends over to its side.
        for spacing in [1.0, 2.5] {
            let steps = 2000;
            let long: f64 = (0..steps)
                .map(|i| {
                    far(
                        stem.axis(i as f64 / steps as f64, spacing)[0],
                        stem.axis((i + 1) as f64 / steps as f64, spacing)[0],
                    )
                })
                .sum();
            assert!((long - stem.length * spacing).abs() < 1e-3 * long);
            let end = stem.axis(1.0, spacing)[0];
            assert!(end[1] > 0.0 && (end[2].atan2(end[0]) - 2.0).abs() < 1e-9);
        }
        // Thin at the root and widest at the end; the helix makes all its turns on the way.
        assert_eq!(
            (stem.radius(0.0), stem.radius(1.0), stem.along(0.0), stem.along(stem.turns)),
            (STEM_ROOT * stem.width, stem.width, 0.0, 1.0)
        );
        assert_eq!((stem.axis(0.0, 1.0)[0], stem.axis(0.0, 3.0)[0]), ([0.0; 3], [0.0; 3]));
        assert!(stem.radius(0.5) < 0.3 * stem.width + 1e-9 && (stem.turns_at(stem.along(77.0)) - 77.0).abs() < 1e-9);
        // There and back: a point of the disc is found again from where it is on the stem.
        for (x, y) in [(150.25, 20.5), (-3.5, 190.0), (-120.0, -80.5), (40.0, -0.25), (0.5, 0.25), (60.0, 0.25)] {
            for spacing in [1.0, 3.0] {
                let at = stem.at(x, y, (x, y), 0.0, spacing);
                let (along, angle, out) = stem.around(at, spacing).unwrap();
                assert!((out - stem.radius(along)).abs() < 1e-6, "{x} {y}");
                let back = stem.flat(along, angle);
                assert!((back.0 - x).abs() < 1e-6 && (back.1 - y).abs() < 1e-6, "{x} {y}: {back:?}");
                // What stands out from the stem is further from its middle, at the same place.
                let (higher, turned, further) = stem.around(stem.at(x, y, (x, y), 5.0, spacing), spacing).unwrap();
                assert!((higher - along).abs() < 1e-9 && (further - out - 5.0).abs() < 1e-6);
                assert!((turned - angle).abs() < 1e-6);
            }
        }
        // One ring further out is one turn further along, at the same angle around the stem.
        let (a, b) = (stem.around(stem.at(50.0, -30.0, (50.0, -30.0), 0.0, 1.0), 1.0).unwrap(), 50f64.hypot(30.0));
        let next =
            stem.around(stem.at(50.0 * (b + 1.0) / b, -30.0 * (b + 1.0) / b, (50.0, -30.0), 0.0, 1.0), 1.0).unwrap();
        assert!((next.1 - a.1).abs() < 1e-9 && (stem.turns_at(next.0) - stem.turns_at(a.0) - 1.0).abs() < 1e-6);
        // Where a ring ends and the next begins, the corners of a cell stay together.
        let (above, below) =
            (stem.at(100.0, -0.5, (100.0, 0.5), 0.0, 1.0), stem.at(100.0, 0.5, (100.0, 0.5), 0.0, 1.0));
        assert!(far(above, below) < 2.0 && far(stem.at(100.0, -0.5, (100.0, -0.5), 0.0, 1.0), below) > 2.0);
        // Before the root and beyond the end there is no stem.
        assert_eq!(stem.around([0.0, -5.0, 0.0], 1.0), None);
        let [end, bent, _] = stem.axis(1.0, 1.0);
        let on: [f64; 3] = std::array::from_fn(|i| end[i] + 3.0 * bent[i]);
        let past: [f64; 3] = std::array::from_fn(|i| 1.02 * end[i]);
        assert!(stem.around(on, 1.0).is_some_and(|(along, _, out)| along > 0.999 && (out - 3.0).abs() < 1e-6));
        assert!(stem.around(past, 1.0).is_none_or(|(along, ..)| along < 1.0));
    }

    #[test]
    fn stacked_tensors_follow_the_flow_of_the_data() {
        let model = model(&[
            ("output.weight", [1000, 64]),
            ("token_embd.weight", [1000, 64]),
            ("blk.1.attn_q.weight", [64, 64]),
            ("blk.0.attn_q.weight", [64, 64]),
            ("blk.0.ffn_up.weight", [128, 64]),
            ("output_norm.weight", [64, 1]),
        ]);
        let s = arrange(&model, Arrangement::Stacked);
        assert!(s.stacked() && !arrange(&model, Arrangement::Logical).stacked());
        // Embedding, block 0, block 1, the last normalization, the output head.
        let lifts: Vec<f64> = [1, 3, 4, 2, 5, 0].iter().map(|&t| s.lift_of(t)).collect();
        assert_eq!(lifts[0], 0.0);
        assert!(lifts.windows(2).all(|w| w[0] < w[1]), "{lifts:?}");
        assert_eq!(s.top(), lifts[5]);
        // Tensors of one block are one step apart, blocks further.
        assert!((lifts[2] - lifts[1] - s.lift_step).abs() < 1e-9);
        assert!(lifts[3] - lifts[2] > 2.0 * s.lift_step);
        // Every tensor keeps its shape and is centred on the axis.
        for t in 0..6 {
            let r = s.rect(t).unwrap();
            assert!((r.x + r.w / 2.0).abs() < 1e-9 && (r.y + r.h / 2.0).abs() < 1e-9);
        }
        assert_eq!(s.rect(3).map(|r| (r.w, r.h)), Some((64.0, 64.0)));
        assert_eq!(s.hit_in(3, -32.0, -32.0), Some((3, 0, 0)));
        assert_eq!(s.hit_in(3, 31.5, 31.5), Some((3, 63, 63)));
        assert_eq!(s.hit_in(3, 40.0, 0.0), None);
    }

    fn model(names_shapes: &[(&str, [u64; 2])]) -> Model {
        let tensors = names_shapes
            .iter()
            .map(|(n, s)| TensorMeta::new(n.to_string(), s.to_vec(), DType::F32, 0, 0, s[0] * s[1] * 4))
            .collect();
        Model { files: vec![], tensors, metadata: vec![], format: "test" }
    }

    #[test]
    fn groups_and_no_overlap() {
        let m = model(&[
            ("embed.weight", [1000, 64]),
            ("layers.1.a.weight", [64, 64]),
            ("layers.0.a.weight", [64, 64]),
            ("layers.0.b.weight", [256, 64]),
            ("layers.1.b.weight", [256, 64]),
            ("empty", [0, 4]),
            ("layers.10.a.weight", [64, 64]),
            ("layers.2.a.weight", [64, 64]),
        ]);
        let l = layout(&m);
        let labels: Vec<&str> = l.groups.iter().map(|g| g.label.as_str()).collect();
        assert_eq!(labels, ["model", "layers.0", "layers.1", "layers.2", "layers.10"]);
        assert!(l.rects[5].is_none());
        let placed: Vec<Rect64> = l.rects.iter().flatten().copied().collect();
        assert_eq!(placed.len(), 7);
        for (i, a) in placed.iter().enumerate() {
            assert!(a.x >= l.bounds.x && a.right() <= l.bounds.right() && a.bottom() <= l.bounds.bottom());
            for b in &placed[i + 1..] {
                assert!(!a.intersects(b), "{a:?} overlaps {b:?}");
            }
        }
        // Hit testing finds the tensor whose rectangle holds the point.
        let r = l.rects[3].unwrap();
        assert_eq!(l.tensor_at(r.x + 1.0, r.y + 1.0), Some(3));
        assert_eq!(l.tensor_at(-5.0, -5.0), None);
        assert_eq!(l.hit(r.x + 10.5, r.y + 200.5), Some((3, 200, 10)));
    }

    #[test]
    fn tall_tensors_are_cut_into_bands() {
        assert_eq!(banding(4096, 4096), (4096, 1));
        assert_eq!(banding(8192, 2048), (8192, 1));
        let (per, n) = banding(250_000, 2048);
        assert_eq!(per % BAND_QUANTUM, 0);
        assert!(per * n >= 250_000 && per * (n - 1) < 250_000);
        assert!((8..=14).contains(&n));

        let m = model(&[("embed.weight", [250_000, 2048]), ("layers.0.w", [2048, 2048])]);
        let l = layout(&m);
        let bands = &l.bands[0];
        assert_eq!(bands.len() as u64, n);
        assert_eq!(bands.iter().map(|b| b.rows).sum::<u64>(), 250_000);
        let outer = l.rects[0].unwrap();
        assert!(outer.h / outer.w < 2.0 && outer.w / outer.h < 2.0);
        // A point in the third band maps to a row two bands down.
        let b = bands[2];
        assert_eq!(l.hit(b.rect.x + 5.5, b.rect.y + 7.5), Some((0, 2 * per + 7, 5)));
        // The gap between bands belongs to no row.
        assert_eq!(l.hit(bands[0].rect.right() + 1.0, b.rect.y + 7.5), None);
        assert_eq!(l.bands[1].len(), 1);
    }
}
