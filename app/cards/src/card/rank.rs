//! Moe, and the rank a run earns. Moe wears a helmet whose face is Strata's mark: two steel bars and the green one as a
//! visor. The fastest writing test decides the rank, and the rank decides the outfit and the scene.
use super::*;

pub struct Rank {
    /// The top speed, in tokens a second, this rank starts at.
    pub from: f64,
    pub name: &'static str,
    pub flavor: &'static str,
}
pub const RANKS: [Rank; 7] = [
    Rank { from: 0., name: "Night Shift", flavor: "Runs while you sleep." },
    Rank { from: 30., name: "Agent Zero", flavor: "Licence to generate." },
    Rank { from: 60., name: "Redline", flavor: "Fans up. Needle buried." },
    Rank { from: 120., name: "Afterburner", flavor: "Left the cloud behind." },
    Rank { from: 250., name: "Sound Barrier", flavor: "You hear it after it’s done." },
    Rank { from: 500., name: "Warp Drive", flavor: "Skipped the loading screen." },
    Rank { from: 1000., name: "Speed of Light", flavor: "Physics would like a word." },
];

pub fn rank_of(speed: f64) -> usize {
    RANKS.iter().rposition(|r| speed >= r.from).unwrap_or(0)
}

const NIGHT: &str = "#0B0E10";
const CLOTH: &str = "#1B2127";
const FOLD: &str = "#2A323A";
const STEEL: &str = "#AEB8C2";
const GREEN: &str = "#34D399";
const MINT: &str = "#B6F7DC";

/// The helmet around (0, 0), its visor the mark's wide bar. `light` is the pale shell. Light falls from the upper left, and
/// the visor shines on what is near it.
fn helmet(light: bool, jaw: &str) -> String {
    const SHELL: &str = "M0 -138C72 -138 110 -96 110 -32L106 44C104 78 82 104 50 118L22 126H-22L-50 118C-82 104 -104 78 -106 44L-110 -32C-110 -96 -72 -138 0 -138Z";
    let (shell, bar, seam, shine, glow) =
        if light { ("shell-light", "dark-bar", "#7E8B97", 0.95, 0.5) } else { ("shell-dark", "steel-bar", "#080A0C", 0.42, 0.42) };
    format!(
        r##"<ellipse rx="230" ry="150" fill="url(#visor-glow)"/>
        <path d="{SHELL}" fill="url(#{shell})"/><clipPath id="shell"><path d="{SHELL}"/></clipPath>
        <g clip-path="url(#shell)"><rect x="-120" y="-140" width="240" height="270" fill="url(#shell-side)"/>
        <rect x="-120" y="40" width="240" height="90" fill="url(#shell-low)"/>
        <ellipse cx="-46" cy="-112" rx="50" ry="17" transform="rotate(-22 -46 -112)" fill="#FFFFFF" opacity="{shine}" filter="url(#soft-9)"/>
        <ellipse rx="150" ry="74" fill="url(#bounce)" opacity="{glow}"/>
        <path d="{SHELL}" fill="none" stroke="url(#back-light)" stroke-width="12" opacity=".6" filter="url(#soft-6)"/>
        <path d="M-112 -38H112M-112 38H112" stroke="{seam}" stroke-width="3.5"/><path d="M-112 -40.6H112M-112 40.6H112" stroke="#FFFFFF" stroke-width="1.2" opacity=".16"/>
        <rect x="-128" y="-26" width="256" height="76" rx="36" fill="#000000" opacity=".5" filter="url(#soft-6)"/></g>
        <rect x="-83" y="-101" width="166" height="48" rx="24" fill="#000000" opacity=".32"/><rect x="-80" y="-98" width="160" height="42" rx="21" fill="url(#{bar})"/>
        <rect x="-72" y="-94.5" width="144" height="13" rx="6.5" fill="url(#bar-gloss)"/>{jaw}
        <rect x="-126" y="-35" width="252" height="70" rx="35" fill="#050708"/><rect x="-125" y="-34" width="250" height="68" rx="34" fill="none" stroke="url(#frame)" stroke-width="2"/>
        <rect x="-117" y="-26" width="234" height="52" rx="26" fill="url(#visor)"/>
        <clipPath id="glass"><rect x="-117" y="-26" width="234" height="52" rx="26"/></clipPath>
        <g clip-path="url(#glass)"><rect x="-117" y="-26" width="234" height="52" fill="url(#visor-depth)"/>
        <ellipse cx="-66" cy="2" rx="62" ry="24" fill="#EAFFF6" opacity=".45" filter="url(#soft-9)"/>
        <path d="M-120 -30H120V-10C60 4 -60 4 -120 -10Z" fill="url(#visor-sky)"/>
        <path d="M-70 -30H-40L-68 30H-98Z" fill="#FFFFFF" opacity=".26"/><path d="M-28 -30H-18L-46 30H-56Z" fill="#FFFFFF" opacity=".18"/>
        <ellipse cx="60" cy="27" rx="60" ry="7" fill="#B6F7DC" opacity=".55" filter="url(#soft-3)"/></g>
        <rect x="-116.2" y="-25.2" width="232.4" height="50.4" rx="25.2" fill="none" stroke="url(#visor-edge)" stroke-width="1.6"/>
        <path d="{SHELL}" fill="none" stroke="url(#rim)" stroke-width="2.4"/>"##
    )
}
fn jaw(light: bool) -> String {
    format!(
        r##"<rect x="-83" y="53" width="166" height="48" rx="24" fill="#000000" opacity=".32"/><rect x="-80" y="56" width="160" height="42" rx="21" fill="url(#{})"/><rect x="-72" y="59.5" width="144" height="13" rx="6.5" fill="url(#bar-gloss)"/>"##,
        if light { "dark-bar" } else { "steel-bar" }
    )
}

/// Neck and shoulders, with `front` on the chest, in the same light, and in the helmet's shadow.
fn shoulders(fill: &str, front: &str) -> String {
    const BODY: &str = "M-58 134C-70 160 -120 172 -166 190C-206 206 -224 244 -230 330V420H230V330C224 244 206 206 166 190C120 172 70 160 58 134Z";
    format!(
        r##"<path d="M-52 96H52L60 170H-60Z" fill="#0A0D0F"/><path d="{BODY}" fill="{fill}"/>
        <clipPath id="body"><path d="{BODY}"/></clipPath><g clip-path="url(#body)">{front}
        <rect x="-240" y="120" width="480" height="310" fill="url(#body-light)"/><rect x="-240" y="120" width="480" height="310" fill="url(#body-side)"/>
        <ellipse cy="134" rx="92" ry="22" fill="#000000" opacity=".5" filter="url(#soft-9)"/>
        <path d="{BODY}" fill="none" stroke="#6EE7B7" stroke-width="10" opacity=".3" filter="url(#soft-6)"/></g>
        <path d="{BODY}" fill="none" stroke="url(#rim)" stroke-width="2.4"/>"##
    )
}

/// What is behind Moe, and Moe. The visor's middle is (0, 0); the picture runs from -212 to 212 and from -224 to 326.
pub(super) fn scene(index: usize) -> String {
    let mut back = String::new();
    let figure = match index {
        0 => {
            back += r##"<circle cx="-122" cy="-128" r="112" fill="url(#halo)"/><circle cx="-122" cy="-128" r="70" fill="url(#moon)"/><circle cx="-148" cy="-146" r="13" fill="#8D9BA7" fill-opacity=".5"/><circle cx="-164" cy="-106" r="9" fill="#8D9BA7" fill-opacity=".5"/><circle cx="-116" cy="-178" r="8" fill="#8D9BA7" fill-opacity=".5"/>"##;
            for (i, (x, h)) in [(-212, 150), (-172, 236), (-130, 184), (96, 170), (138, 226), (180, 140)].into_iter().enumerate() {
                let _ = write!(back, r##"<rect x="{x}" y="{}" width="38" height="{h}" fill="#192026"/>"##, 230 - h);
                for k in 0..h / 26 {
                    if (k * 7 + i as i32 * 5) % 4 != 1 {
                        let (dx, color) = (if (k + i as i32) % 2 == 0 { 8 } else { 22 }, if (k + i as i32) % 5 == 0 { GREEN } else { "#3B4650" });
                        let _ = write!(back, r##"<rect x="{}" y="{}" width="8" height="10" fill="{color}"/>"##, x + dx, 240 - h + k * 26);
                    }
                }
            }
            // The hood stands behind the helmet and falls over the shoulders.
            back += &format!(
                r##"<path d="M0 -186C96 -186 152 -118 150 -26C148 60 160 120 196 190H-196C-160 120 -148 60 -150 -26C-152 -118 -96 -186 0 -186Z" fill="{FOLD}"/>
                <path d="M0 -164C82 -164 130 -106 128 -26C126 50 120 110 92 176H-92C-120 110 -126 50 -128 -26C-130 -106 -82 -164 0 -164Z" fill="#0A0D0F"/>
                <path d="M0 -186C96 -186 152 -118 150 -26C148 60 160 120 196 190H-196C-160 120 -148 60 -150 -26C-152 -118 -96 -186 0 -186Z" fill="none" stroke="url(#rim)" stroke-width="3"/>"##
            );
            shoulders(FOLD, &format!(r##"<path d="M-60 130L0 236L60 130V420H-60Z" fill="{CLOTH}"/><path d="M-26 196V268M26 196V268" stroke="{STEEL}" stroke-width="5" stroke-linecap="round"/>"##))
                + &helmet(false, &jaw(false))
        }
        1 => {
            back += r##"<circle cy="-6" r="236" fill="url(#halo)"/><circle cy="-6" r="184" fill="url(#target)"/><circle cy="-6" r="150" fill="none" stroke="#C3CCD3" stroke-width="2"/>
                <path d="M-212 -6H-160M160 -6H212M0 -218V-166" stroke="#34D399" stroke-width="5"/>"##;
            shoulders(
                "#12161A",
                &format!(
                    r##"<path d="M-62 130L0 330L62 130Z" fill="#F2F5F7"/><path d="M-15 160H15L10 184L22 300L0 330L-22 300L-10 184Z" fill="{GREEN}"/>
                    <path d="M-15 160H15L10 184H-10Z" fill="#0F9F70"/>
                    <path d="M-62 128L-100 172L-74 196L-92 212L0 340L-30 236Z" fill="#262D34"/><path d="M62 128L100 172L74 196L92 212L0 340L30 236Z" fill="#20262C"/>
                    <path d="M-60 132L-18 164L-48 192ZM60 132L18 164L48 192Z" fill="#FFFFFF"/>
"##
                ),
            ) + &helmet(false, &jaw(false))
        }
        2 => {
            // A rev counter with its needle past the last mark.
            for i in 0..=24 {
                let a = (-205. + i as f32 * 9.6).to_radians();
                let long = i % 4 == 0;
                let (r1, r2) = (if long { 158. } else { 170. }, 188.);
                let hot = i >= 18;
                let _ = write!(
                    back,
                    r##"<path d="M{:.1} {:.1}L{:.1} {:.1}" stroke="{}" stroke-width="{}" stroke-linecap="round"/>"##,
                    r1 * a.cos(), r1 * a.sin(), r2 * a.cos(), r2 * a.sin(), if hot { GREEN } else { "#66727E" }, if long { 7 } else { 3 }
                );
            }
            let point = |deg: f32, r: f32| (r * deg.to_radians().cos(), r * deg.to_radians().sin());
            let ((ax, ay), (bx, by)) = (point(-32., 203.), point(25., 203.));
            let _ = write!(back, r##"<path d="M{ax:.1} {ay:.1}A203 203 0 0 1 {bx:.1} {by:.1}" fill="none" stroke="{GREEN}" stroke-width="7"/>"##);
            let (nx, ny) = point(-12., 196.);
            let _ = write!(back, r##"<path d="M0 -9L{nx:.1} {ny:.1}L0 9Z" fill="{MINT}"/>"##);
            shoulders(
                "#E3E9ED",
                &format!(
                    r##"<path d="M0 130H240V430H0Z" fill="#AEB9C3"/><path d="M-126 160L-88 160L-60 430H-112ZM126 160L88 160L60 430H112Z" fill="#14191D"/>
                    <path d="M-72 128H72L62 186H-62Z" fill="#14191D"/><rect x="-62" y="166" width="124" height="10" fill="{GREEN}"/>"##
                ),
            ) + &helmet(true, &jaw(true))
                + &format!(r##"<path d="M-17 -138H-5V-98H-17ZM5 -138H17V-98H5Z" fill="{GREEN}"/>"##)
        }
        3 => {
            back += &format!(
                r##"<path d="M0 -214L60 -40L226 138V196L60 150H-60L-226 196V138L-60 -40Z" fill="#43505B"/><path d="M0 -214L60 -40L226 138V196L60 150H0Z" fill="#2C363F"/>
                <path d="M0 -214L60 -40L226 138M0 -214L-60 -40L-226 138" fill="none" stroke="{GREEN}" stroke-width="3" opacity=".8"/>
                <path d="M-176 156L-150 146L-140 330H-190ZM176 156L150 146L140 330H190Z" fill="url(#flame)"/>
                <path d="M-168 156L-157 150L-153 262H-176ZM168 156L157 150L153 262H176Z" fill="url(#flame-core)"/>"##
            );
            let mask = format!(
                r##"<path d="M-62 40H62L50 104L22 134H-22L-50 104Z" fill="#0D1114"/><rect x="-52" y="52" width="104" height="30" rx="15" fill="url(#steel-bar)"/>
                <circle cy="106" r="17" fill="{CLOTH}" stroke="{STEEL}" stroke-width="4"/><path d="M-7 106H7M-7 100H7M-7 112H7" stroke="{STEEL}" stroke-width="2.5"/>"##
            );
            shoulders(
                CLOTH,
                &format!(
                    r##"<path d="M-150 170L-96 160L-44 430H-104ZM150 170L96 160L44 430H104Z" fill="{FOLD}"/>
                    <path d="M0 122C0 190 -40 190 -40 250V430" fill="none" stroke="#39434D" stroke-width="24"/>
                    <path d="M-26 168L-46 184M-32 192L-54 204M-50 224H-28M-51 244H-29M-51 264H-29M-51 284H-29" stroke="{NIGHT}" stroke-width="4"/>
"##
                ),
            ) + r##"<rect x="-130" y="-52" width="26" height="104" rx="12" fill="#2A323A"/><rect x="104" y="-52" width="26" height="104" rx="12" fill="#1B2127"/>"##
                + &helmet(false, &mask)
        }
        4 => {
            // A vapour cone: rings that widen behind him.
            for i in (0..7).rev() {
                let f = i as f32;
                let _ = write!(
                    back,
                    r##"<ellipse cy="{}" rx="{}" ry="{}" fill="{MINT}" fill-opacity=".045" stroke="{}" stroke-width="{}" stroke-opacity="{}"/>"##,
                    -52. + f * 20., 118. + f * 25., 100. + f * 17., if i % 2 == 0 { GREEN } else { "#DDE5EA" }, 5. - f * 0.5, 0.85 - f * 0.1
                );
            }
            shoulders(
                CLOTH,
                &format!(
                    r##"<path d="M-240 226L0 300L240 226V260L0 334L-240 260Z" fill="{STEEL}"/><path d="M-240 274L0 348L240 274V292L0 366L-240 292Z" fill="{GREEN}"/>
                    <path d="M-74 140H74L58 188H-58Z" fill="{FOLD}"/>"##
                ),
            ) + r##"<path d="M-100 -58L-152 -34L-152 34L-100 58Z" fill="url(#cup)"/><path d="M100 -58L152 -34L152 34L100 58Z" fill="url(#cup)"/><path d="M-152 -34L-100 -58M152 -34L100 -58" stroke="#FFFFFF" stroke-width="2" opacity=".7"/><path d="M-139 -28V28M139 -28V28" stroke="#0D1114" stroke-width="7" stroke-linecap="round"/><path d="M-139 -24V24M139 -24V24" stroke="#34D399" stroke-width="2.5" stroke-linecap="round"/>"##
                + &helmet(false, &jaw(false))
        }
        5 => {
            for i in 0..64 {
                let a = (i as f32 * 5.625 + (i * 37 % 11) as f32 * 0.4).to_radians();
                let (r1, r2) = (128. + (i * 53 % 70) as f32, 230. + (i * 31 % 90) as f32);
                let color = [GREEN, "#EAF1F4", "#8FA0AE"][i * 7 % 3];
                let half = 1. + (i * 13 % 4) as f32 * 0.9;
                let (c, s) = (a.cos(), a.sin());
                let _ = write!(
                    back,
                    r##"<path d="M{:.1} {:.1}L{:.1} {:.1}L{:.1} {:.1}Z" fill="{color}" opacity=".9"/>"##,
                    r1 * c, r1 * s, r2 * c - half * s, r2 * s + half * c, r2 * c + half * s, r2 * s - half * c
                );
            }
            shoulders(
                "#D5DDE3",
                &format!(
                    r##"<path d="M0 130H240V430H0Z" fill="#9BA7B2"/><path d="M-240 252H-150L-128 430H-240ZM240 252H150L128 430H240Z" fill="#59646F"/>"##
                ),
            ) + r##"<path d="M-124 118V150C-124 172 -70 188 0 188S124 172 124 150V118Z" fill="url(#ring-side)"/><ellipse cy="118" rx="124" ry="36" fill="url(#ring-top)"/><ellipse cy="116" rx="102" ry="25" fill="#0A0D0F"/>
                <circle cx="110" cy="-136" r="26" fill="url(#visor-glow)"/><path d="M98 -44L110 -130" stroke="url(#ring-side)" stroke-width="5" stroke-linecap="round"/><path d="M88 -30L92 -58Q99 -66 107 -56L110 -30Z" fill="url(#cup)"/><circle cx="110" cy="-136" r="8" fill="#34D399"/><circle cx="107.500" cy="-138.500" r="2.500" fill="#FFFFFF" opacity=".8"/>"##
                + &helmet(false, &jaw(false))
        }
        _ => {
            for i in 0..28 {
                let (a, half) = ((i as f32 * 12.857_f32).to_radians(), if i % 2 == 0 { 0.075_f32 } else { 0.035 });
                let _ = write!(
                    back,
                    r##"<path d="M0 0L{:.1} {:.1}L{:.1} {:.1}Z" fill="url(#ray)" opacity="{}"/>"##,
                    420. * (a - half).cos(), 420. * (a - half).sin(), 420. * (a + half).cos(), 420. * (a + half).sin(), if i % 2 == 0 { 0.95 } else { 0.6 }
                );
            }
            back += &format!(r##"<circle r="210" fill="url(#core)"/><circle r="172" fill="none" stroke="#FFFFFF" stroke-width="3"/><circle r="190" fill="none" stroke="{GREEN}" stroke-width="6"/>"##);
            shoulders(
                "#F6FAFB",
                &format!(
                    r##"<path d="M0 130H240V430H0Z" fill="#BAC8CF"/><path d="M-240 236L-86 178L-40 430H-240ZM240 236L86 178L40 430H240Z" fill="#DDE7EB"/>
                    <path d="M-86 178L-40 430M86 178L40 430" stroke="{GREEN}" stroke-width="6"/>
                    <circle cy="178" r="20" fill="#0D1114"/><circle cy="178" r="13" fill="{GREEN}"/><circle cy="178" r="6" fill="#FFFFFF"/>"##
                ),
            ) + &helmet(true, &jaw(true))
        }
    };
    back + &figure
}

pub(super) const DEFS: &str = r##"
    <filter id="soft-3" x="-50%" y="-200%" width="200%" height="500%"><feGaussianBlur stdDeviation="3"/></filter><filter id="soft-6" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>
    <filter id="soft-9" x="-50%" y="-150%" width="200%" height="400%"><feGaussianBlur stdDeviation="9"/></filter><linearGradient id="back-light" gradientUnits="userSpaceOnUse" x1="10" x2="108" y1="0" y2="20"><stop stop-color="#6EE7B7" stop-opacity="0"/><stop offset="1" stop-color="#6EE7B7"/></linearGradient>
    <linearGradient id="visor" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#8FF5CF"/><stop offset=".42" stop-color="#34D399"/><stop offset=".8" stop-color="#0FA374"/><stop offset="1" stop-color="#087A56"/></linearGradient>
    <linearGradient id="visor-depth" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#04342A" stop-opacity="0"/><stop offset=".5" stop-color="#04342A" stop-opacity=".06"/><stop offset="1" stop-color="#04342A" stop-opacity=".42"/></linearGradient>
    <linearGradient id="visor-sky" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".62"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".08"/></linearGradient>
    <linearGradient id="visor-edge" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".95"/><stop offset=".5" stop-color="#FFFFFF" stop-opacity=".1"/><stop offset="1" stop-color="#D5F5E8" stop-opacity=".6"/></linearGradient>
    <linearGradient id="frame" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".5"/><stop offset=".4" stop-color="#FFFFFF" stop-opacity=".05"/><stop offset="1" stop-color="#34D399" stop-opacity=".5"/></linearGradient>
    <radialGradient id="visor-glow"><stop stop-color="#34D399" stop-opacity=".5"/><stop offset="1" stop-color="#34D399" stop-opacity="0"/></radialGradient>
    <radialGradient id="bounce"><stop offset=".35" stop-color="#34D399"/><stop offset="1" stop-color="#34D399" stop-opacity="0"/></radialGradient>
    <linearGradient id="shell-dark" x1=".12" x2=".88" y1="0" y2="1"><stop stop-color="#66727F"/><stop offset=".3" stop-color="#3B454F"/><stop offset=".62" stop-color="#1D2329"/><stop offset="1" stop-color="#0C0F12"/></linearGradient>
    <linearGradient id="shell-light" x1=".12" x2=".88" y1="0" y2="1"><stop stop-color="#FFFFFF"/><stop offset=".38" stop-color="#EDF2F5"/><stop offset=".68" stop-color="#BECAD3"/><stop offset="1" stop-color="#8896A3"/></linearGradient>
    <linearGradient id="shell-side" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#000000" stop-opacity=".22"/><stop offset=".16" stop-color="#000000" stop-opacity="0"/><stop offset=".6" stop-color="#000000" stop-opacity="0"/><stop offset="1" stop-color="#000000" stop-opacity=".34"/></linearGradient>
    <linearGradient id="shell-low" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#000000" stop-opacity="0"/><stop offset="1" stop-color="#000000" stop-opacity=".42"/></linearGradient>
    <linearGradient id="steel-bar" x1="0" x2=".25" y1="0" y2="1"><stop stop-color="#FFFFFF"/><stop offset=".42" stop-color="#DCE3E9"/><stop offset=".56" stop-color="#A7B3BE"/><stop offset="1" stop-color="#76838F"/></linearGradient>
    <linearGradient id="dark-bar" x1="0" x2=".25" y1="0" y2="1"><stop stop-color="#56616C"/><stop offset=".45" stop-color="#262E35"/><stop offset=".56" stop-color="#12171B"/><stop offset="1" stop-color="#2A333B"/></linearGradient>
    <linearGradient id="bar-gloss" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".7"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".04"/></linearGradient>
    <radialGradient id="body-light" gradientUnits="userSpaceOnUse" cx="-120" cy="180" r="190"><stop stop-color="#FFFFFF" stop-opacity=".22"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>
    <linearGradient id="body-side" x1="0" x2="1" y1="0" y2=".3"><stop offset=".45" stop-color="#000000" stop-opacity="0"/><stop offset="1" stop-color="#000000" stop-opacity=".26"/></linearGradient>
    <radialGradient id="halo"><stop offset=".55" stop-color="#D5F5E8" stop-opacity=".34"/><stop offset="1" stop-color="#D5F5E8" stop-opacity="0"/></radialGradient>
    <radialGradient id="moon" cx=".34" cy=".3" r=".78"><stop stop-color="#FFFFFF"/><stop offset=".5" stop-color="#DCE4EA"/><stop offset="1" stop-color="#8C9AA6"/></radialGradient>
    <radialGradient id="target" cx=".4" cy=".3" r=".8"><stop stop-color="#FFFFFF"/><stop offset=".6" stop-color="#E8EDF0"/><stop offset="1" stop-color="#B9C6CF"/></radialGradient>
    <linearGradient id="cup" x1="0" x2=".3" y1="0" y2="1"><stop stop-color="#E9EEF2"/><stop offset=".45" stop-color="#A3AFBA"/><stop offset="1" stop-color="#4A555F"/></linearGradient>
    <linearGradient id="ring-side" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#C9D2DA"/><stop offset=".25" stop-color="#94A1AD"/><stop offset=".6" stop-color="#5D6974"/><stop offset="1" stop-color="#8794A0"/></linearGradient>
    <linearGradient id="ring-top" x1="0" x2="1" y1="0" y2=".4"><stop stop-color="#FFFFFF"/><stop offset=".6" stop-color="#DCE4EA"/><stop offset="1" stop-color="#A9B6C1"/></linearGradient>
    <linearGradient id="rim" gradientUnits="userSpaceOnUse" x1="-230" x2="230" y1="0" y2="0"><stop stop-color="#34D399" stop-opacity=".9"/><stop offset=".45" stop-color="#34D399" stop-opacity="0"/><stop offset=".7" stop-color="#34D399" stop-opacity="0"/><stop offset="1" stop-color="#34D399" stop-opacity=".7"/></linearGradient>
    <linearGradient id="flame" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#34D399"/><stop offset="1" stop-color="#34D399" stop-opacity="0"/></linearGradient>
    <linearGradient id="flame-core" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#FFFFFF"/><stop offset="1" stop-color="#B6F7DC" stop-opacity="0"/></linearGradient>
    <radialGradient id="ray" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="400"><stop offset=".3" stop-color="#FFFFFF"/><stop offset=".6" stop-color="#34D399" stop-opacity=".8"/><stop offset="1" stop-color="#34D399" stop-opacity="0"/></radialGradient>
    <radialGradient id="core"><stop stop-color="#FFFFFF"/><stop offset=".62" stop-color="#B6F7DC" stop-opacity=".9"/><stop offset="1" stop-color="#34D399" stop-opacity="0"/></radialGradient>
    <radialGradient id="backdrop" gradientUnits="userSpaceOnUse" cx="0" cy="-20" r="330"><stop stop-color="#1D3A33"/><stop offset=".6" stop-color="#11191A"/><stop offset="1" stop-color="#0B0E10"/></radialGradient>
    <linearGradient id="floor" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#0B0E10" stop-opacity="0"/><stop offset="1" stop-color="#0B0E10" stop-opacity=".7"/></linearGradient>
    <radialGradient id="stage-light" cx=".12" cy="0" r=".9"><stop stop-color="#FFFFFF" stop-opacity=".12"/><stop offset=".6" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>
    <linearGradient id="lip" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".7"/><stop offset=".4" stop-color="#FFFFFF" stop-opacity=".1"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".4"/></linearGradient>
    <linearGradient id="smoke" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#1A2A27" stop-opacity=".5"/><stop offset="1" stop-color="#070A0B" stop-opacity=".66"/></linearGradient>"##;

pub(super) fn artwork(data: &Card, p: &Palette) -> Result<Art> {
    let index = rank_of(data.speeds[data.top()].unwrap_or(0.));
    let rank = &RANKS[index];
    let (x, y, w, h) = glass::WINDOW;
    let (corner, inset, middle) = (glass::CORNER, glass::INSET, x + w / 2.);
    // The name is on a pane of dark glass, the outfit shows through it.
    const PLATE: f32 = 102.;
    let plate = (x + inset, y + h - inset - PLATE, w - 2. * inset, PLATE);
    let label = if rank.from > 0. { format!("{}+ TOK/S", crate::fit::grouped(rank.from)) } else { "ON DUTY".into() };
    let badge_width = width(&label, 700, 15., 0.054)? + 30.;
    let badge = (x + w - inset - 4. - badge_width, y + inset + 4., badge_width, 34.);
    // The picture is dark on the white card, like a poster.
    let under = format!(
        r##"<defs>{DEFS}<clipPath id="stage"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{corner}"/></clipPath></defs>
        <g clip-path="url(#stage)"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{NIGHT}"/>
        <g transform="translate({middle} {}) scale(1.045)"><rect x="-212" y="-224" width="424" height="550" fill="url(#backdrop)"/>{}</g>
        <rect x="{x}" y="{}" width="{w}" height="200" fill="url(#floor)"/><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="url(#stage-light)"/></g>"##,
        y + 232.,
        scene(index),
        y + h - 200.
    );
    let pane = |(x, y, w, h): (f32, f32, f32, f32), r: f32| {
        format!(
            r##"<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="url(#smoke)"/><rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="none" stroke="url(#lip)" stroke-width="1.4"/>"##,
            x + 0.7, y + 0.7, w - 1.4, h - 1.4, r - 0.7
        )
    };
    let name = rank.name.to_uppercase();
    let mut over = format!(
        r##"<defs>{DEFS}</defs><rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="none" stroke="url(#lip)" stroke-width="1.8"/>{}{}
        <text x="{middle}" y="{}" text-anchor="middle" font-size="{}" font-weight="900" fill="#FFFFFF">{name}</text>
        <text x="{middle}" y="{}" text-anchor="middle" font-size="19" font-weight="500" fill="#D3DBE1">{}</text>
        <text x="{}" y="{}" text-anchor="middle" font-size="15" font-weight="700" letter-spacing=".8" fill="{MINT}">{label}</text>"##,
        x + 0.9, y + 0.9, w - 1.8, h - 1.8, corner - 0.9,
        pane(plate, glass::BAR_CORNER),
        pane(badge, 17.),
        plate.1 + 52.,
        fit(&name, 900, 42., 376.)?,
        plate.1 + 80.,
        rank.flavor,
        badge.0 + badge_width / 2. + 0.4,
        badge.1 + 22.4
    );
    over += &facts(data, p)?;
    Ok(Art {
        under,
        panes: vec![(plate, glass::BAR_CORNER, 7.), (badge, 17., 5.)],
        over,
        // The faster, the brighter.
        power: 0.6 + index as f32 * 0.09,
    })
}

/// The left side: the computer, the top speed in big, and the other three.
fn facts(data: &Card, p: &Palette) -> Result<String> {
    let (ink, muted, line, lead) = (p.ink, p.muted, p.line, data.top());
    let mut doc = data.heading(p, glass::WINDOW.1, 600.)?;
    doc += &data.hero(p, lead, 388., 168., 600.)?;
    write!(
        doc,
        r##"<defs><linearGradient id="line" gradientUnits="userSpaceOnUse" x1="72" x2="672" y1="0" y2="0"><stop stop-color="{line}"/><stop offset=".7" stop-color="{line}"/><stop offset="1" stop-color="{line}" stop-opacity="0"/></linearGradient></defs>
        <rect x="72" y="426" width="600" height="1.5" fill="url(#line)"/>"##
    )?;
    for (i, row) in (0..4).filter(|&i| i != lead).enumerate() {
        let x = 72 + i * 197;
        write!(
            doc,
            r##"<text x="{x}" y="474" font-size="36" font-weight="900" fill="{ink}">{}<tspan dx="7" font-size="18" font-weight="500" fill="{muted}">tok/s</tspan></text>
            <text x="{x}" y="502" font-size="18" font-weight="500" fill="{muted}">{}</text>"##,
            data.speeds[row].map_or("–".into(), |v| rate(v, row == 3 || v >= 1000.)),
            if row == 3 { data.prefill.as_str() } else { ROWS[row].1 }
        )?;
    }
    doc += &data.signature(p, 580., 672.)?;
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_rank_starts_at_its_own_speed() {
        for (i, rank) in RANKS.iter().enumerate() {
            assert_eq!(rank_of(rank.from), i);
            assert_eq!(rank_of(rank.from - 0.1), i.saturating_sub(1));
        }
        assert_eq!(rank_of(50_000.), RANKS.len() - 1);
    }
}
