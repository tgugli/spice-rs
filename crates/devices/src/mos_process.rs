//! What MOSFET levels 2 and 3 have in common: their channel's process
//! parameters, those that follow from the substrate's doping, and the
//! result of their equations.

use crate::mosfet::Polarity;
use crate::params::Params;
use crate::temperature::Temps;
use crate::{DeviceError, CHARGE};

/// The permittivity of silicon dioxide and of silicon, F/m, with ngspice's
/// constants.
const EPS_OX: f64 = 3.9 * 8.854214871e-12;
pub(crate) const EPS_SI: f64 = 11.7 * 8.854214871e-12;

/// The process parameters of a level 2 or 3 model, at `TNOM`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Process {
    pub polarity: Polarity,
    /// Zero-bias threshold voltage, V, real polarity.
    pub vto: f64,
    /// Transconductance parameter, A/V².
    pub kp: f64,
    /// Body-effect coefficient, √V.
    pub gamma: f64,
    /// Surface potential, V.
    pub phi: f64,
    /// Gate oxide capacitance, F/m².
    pub cox: f64,
    /// Surface mobility, cm²/(V s).
    pub u0: f64,
    /// Substrate doping, 1/cm³; 0 if not given.
    pub nsub: f64,
    /// `2 EPS_SI / (q NSUB)`, m²/V: the squared width of the depletion layer
    /// under 1 V. 0 without `NSUB`.
    pub depletion: f64,
    /// Lateral diffusion, m: how much shorter each end of the channel is
    /// than drawn.
    pub ld: f64,
    /// Junction depth, m.
    pub xj: f64,
    /// Fast surface state density, 1/cm².
    pub nfs: f64,
    /// Width effect on the threshold.
    pub delta: f64,
    /// Maximum carrier drift velocity, m/s; 0 for no limit.
    pub vmax: f64,
}

impl Process {
    /// Read the parameters from a card. `ni` is silicon's intrinsic carrier
    /// density, 1/cm³, and `tnom` the parameters' temperature.
    ///
    /// What the card doesn't give follows from `NSUB`, as in ngspice: `PHI
    /// = 2 vt ln(NSUB / ni)`, `GAMMA = sqrt(2 EPS_SI q NSUB) / Cox`, and
    /// `VTO` from those, the gate's material (`TPG`) and the surface states
    /// (`NSS`). `KP` is `UO Cox`.
    pub fn read(
        p: &mut Params,
        polarity: Polarity,
        tnom: f64,
        ni: f64,
    ) -> Result<Process, DeviceError> {
        let sign = polarity.sign();
        let cox = EPS_OX / p.positive("tox")?.unwrap_or(1e-7);
        let u0 = match (p.positive("uo")?, p.positive("u0")?) {
            (Some(_), Some(_)) => return Err(p.error("uo and u0 are the same parameter".into())),
            (a, b) => a.or(b).unwrap_or(600.0),
        };
        let kp = p.positive("kp")?.unwrap_or(u0 * 1e-4 * cox);
        let vto = match (p.given("vto")?, p.given("vt0")?) {
            (Some(_), Some(_)) => return Err(p.error("vto and vt0 are the same parameter".into())),
            (a, b) => a.or(b),
        };
        let (gamma, phi) = (p.non_negative("gamma")?, p.positive("phi")?);
        let nsub = p.non_negative("nsub")?;
        let tpg = p.given("tpg")?.unwrap_or(1.0);
        if ![-1.0, 0.0, 1.0].contains(&tpg) {
            return Err(p.error(format!("tpg must be -1, 0 or 1, not {tpg}")));
        }
        let nss = p.non_negative("nss")?.unwrap_or(0.0);
        let mut new = Process {
            polarity,
            vto: vto.unwrap_or(0.0),
            kp,
            gamma: gamma.unwrap_or(0.0),
            phi: phi.unwrap_or(0.6),
            cox,
            u0,
            nsub: nsub.unwrap_or(0.0),
            depletion: 0.0,
            ld: p.non_negative("ld")?.unwrap_or(0.0),
            xj: p.non_negative("xj")?.unwrap_or(0.0),
            nfs: p.non_negative("nfs")?.unwrap_or(0.0),
            delta: p.non_negative("delta")?.unwrap_or(0.0),
            vmax: p.non_negative("vmax")?.unwrap_or(0.0),
        };
        let Some(nsub) = nsub else {
            return Ok(new);
        };
        if nsub <= ni {
            return Err(p.error(format!(
                "nsub must be above silicon's own carrier density ({ni:e} per cm³), not {nsub:e}"
            )));
        }
        let doping = nsub * 1e6;
        let vt = crate::temperature::thermal_voltage_at(tnom);
        new.phi = phi.unwrap_or_else(|| (2.0 * vt * (nsub / ni).ln()).max(0.1));
        new.gamma = gamma.unwrap_or_else(|| (2.0 * EPS_SI * CHARGE * doping).sqrt() / cox);
        if vto.is_none() {
            // The work function difference between the gate and the
            // substrate, V: half of the gap to a doped gate's own Fermi
            // level, or aluminium's 3.2 V.
            let gap = crate::temperature::band_gap(tnom);
            let gate = if tpg == 0.0 {
                3.2
            } else {
                3.25 + 0.5 * gap - sign * tpg * 0.5 * gap
            };
            let substrate = 3.25 + 0.5 * gap + sign * 0.5 * new.phi;
            let flat_band = gate - substrate - nss * 1e4 * CHARGE / cox;
            new.vto = flat_band + sign * (new.gamma * new.phi.sqrt() + new.phi);
        }
        new.depletion = 2.0 * EPS_SI / (CHARGE * doping);
        Ok(new)
    }

    /// The built-in part of the threshold at temperature `temps`, V, in the
    /// NMOS frame: the threshold without the body effect.
    pub fn vbi(&self, temps: &Temps, phi: f64) -> f64 {
        let sign = self.polarity.sign();
        let shift = 0.5 * temps.band_gap_narrowing() + sign * 0.5 * (phi - self.phi);
        sign * (self.vto + shift) - self.gamma * self.phi.sqrt()
    }
}

/// The channel at one bias point with `vds >= 0`, in the NMOS frame. Every
/// derivative is with respect to `vgs`, `vds` and `vbs`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Channel {
    /// The current from drain to source, A.
    pub i: f64,
    /// Its derivatives `gm`, `gds` and `gmbs` as ngspice has them, S.
    pub g: [f64; 3],
    /// The gate voltage where it turns on, V, and its derivatives.
    pub von: f64,
    pub dvon: [f64; 3],
    /// The saturation voltage, V, and its derivatives.
    pub vdsat: f64,
    pub dvdsat: [f64; 3],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mos2::Mos2Model;
    use crate::mos3::Mos3Model;
    use crate::temperature::kelvin;

    type Eval = Box<dyn Fn([f64; 3]) -> Channel>;

    /// The channel function of model card `card`, 8 um wide and 1 um long.
    fn channel(card: &str, celsius: f64) -> (f64, Eval) {
        let netlist = format!("t\nM1 d g s b x\n.model x {card}\n.op\n.end\n");
        let netlist = spice_netlist::parse(&netlist).unwrap();
        let model = &netlist.models["x"];
        let polarity = if model.kind == "nmos" {
            Polarity::N
        } else {
            Polarity::P
        };
        let mut p = Params::new(model, "MOSFET");
        let level = p.given("level").unwrap();
        p.given("is").unwrap();
        let pb = p.positive("pb").unwrap().unwrap_or(0.8);
        let tnom = kelvin(27.0).unwrap();
        let temps = Temps {
            t: kelvin(celsius).unwrap(),
            tnom,
        };
        let (l, w) = (1e-6, 8e-6);
        let f: Eval = if level == Some(2.0) {
            let m = Mos2Model::read(&mut p, polarity, tnom).unwrap();
            let c = m.channel(l, w, 1.0, &temps, temps.potential(pb));
            Box::new(move |v| c.eval(v))
        } else {
            let m = Mos3Model::read(&mut p, polarity, tnom).unwrap();
            let c = m.channel(l, w, 1.0, &temps);
            Box::new(move |v| c.eval(v))
        };
        p.finish().unwrap();
        (polarity.sign(), f)
    }

    fn matches_ngspice(table: &str) {
        let mut current = None;
        let mut points = 0;
        for line in table.lines().filter(|l| !l.starts_with('#')) {
            if let Some(model) = line.strip_prefix("model ") {
                let (celsius, card) = model.split_once(' ').unwrap();
                current = Some((model, channel(card, celsius.parse().unwrap())));
                continue;
            }
            let (model, (sign, eval)) = current.as_ref().unwrap();
            let row: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
            let c = eval([row[0], row[1], row[2]]);
            // Without NFS this is off where vdsat isn't positive; ngspice
            // keeps a gm there, and with VMAX a current (see mos2.rs).
            let (level, von) = (&model[model.find("LEVEL").unwrap()..], sign * row[7]);
            let off = sign * row[8] <= 0.0;
            if level.starts_with("LEVEL=2") && !level.contains("NFS") && row[0] <= von && off {
                assert_eq!((c.i, c.g[0], c.vdsat), (0.0, 0.0, 0.0), "{model} at {line}");
                points += 1;
                continue;
            }
            let ours = [c.i, c.g[0], c.g[1], c.g[2], sign * c.von, sign * c.vdsat];
            for (k, (a, b)) in ours.iter().zip(&row[3..]).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-8 * b.abs() + 1e-19,
                    "{model} at {line}: number {k} is {a:e}"
                );
            }
            points += 1;
        }
        assert_eq!(points, 8 * 54);
    }

    #[test]
    fn level_2_matches_ngspice() {
        matches_ngspice(include_str!("../testdata/mos2.txt"));
    }

    /// With a short channel and a high `vds`, the short-channel effect makes
    /// the body factor negative, which `VMAX` has to work with too.
    #[test]
    fn level_2_with_vmax_and_a_negative_body_factor_matches_ngspice() {
        let card = "PMOS(LEVEL=2 TOX=100n NSUB=1e15 VTO=-0.4 PHI=0.8 XJ=0.4u LD=0.15u \
                    VMAX=3e4 NFS=3e11 UO=300)";
        let (_, eval) = channel(card, 27.0);
        for (vgs, vds, want) in [
            (-0.25, 1.0, 3.77964544104e-09),
            (-0.25, 3.0, 1.82174729188e-08),
            (-0.25, 5.0, 5.02069104734e-08),
            (0.25, 1.0, 6.78658039814e-06),
            (0.25, 3.0, 1.50139657276e-05),
            (0.25, 5.0, 2.32345219137e-05),
            (0.75, 5.0, 8.61013675298e-05),
            (1.75, 5.0, 2.44849296128e-04),
        ] {
            let i = eval([vgs, vds, 0.0]).i;
            let error = (i - want).abs();
            assert!(error < 1e-8 * want, "{vgs} {vds}: {i:e}, not {want:e}");
        }
    }

    #[test]
    fn level_3_matches_ngspice() {
        matches_ngspice(include_str!("../testdata/mos3.txt"));
    }
}
