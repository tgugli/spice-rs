// The notice of the ngspice files this is translated from (b4set.c,
// b4temp.c, b4check.c, b4geo.c, b4mpar.c and b4par.c). This file is a changed
// version of them: a translation into Rust with parts left out, by the
// spice-rs project.
//
// /* ******************************************************************************
//    *  BSIM4 4.8.3 released on 05/19/2025                                        *
//    *  BSIM4 Model Equations                                                     *
//    ******************************************************************************
//
//    ******************************************************************************
//    *  Copyright (c) 2025 University of California                               *
//    *                                                                            *
//    *  Project Directors: Prof. Sayeef Salahuddin and Prof. Chenming Hu          *
//    *  Developers list: https://www.bsim.berkeley.edu/models/bsim4/auth_bsim4/   *
//    ******************************************************************************/
//
// /*
// Licensed under Educational Community License, Version 2.0 (the "License"); you may
// not use this file except in compliance with the License. You may obtain a copy of the license at
// http://opensource.org/licenses/ECL-2.0
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations
// under the License.
//
// BSIM4 model is supported by the members of Silicon Integration Initiative's Compact Model Coalition. A link to the most recent version of this
// standard can be found at: http://www.si2.org/cmc
// */
//! The `.model` card of BSIM4: its parameters, their defaults (ngspice's
//! `b4set.c`) and what they come to for one transistor (`b4temp.c`).

use crate::{
    above_zero, Bsim4, Diode, Part, Tunnel, CHARGE, EPS_0, EPS_SI, EXP_THRESHOLD, K_OVER_Q,
};
use spice_compact::{
    sized, Card, Compact, DeviceError, Fingers, Geometry, Params, Polarity, Shrink,
};
use spice_netlist::Model;
use std::f64::consts::PI;

/// What a parameter's default can depend on.
struct Defaults {
    nmos: bool,
    mobmod: u8,
    /// `CF`'s, F/m.
    cf: f64,
    keta: f64,
    drout: f64,
    ckappas: f64,
}

sized! { c: Defaults;
    cdsc "cdsc" 2.4e-4;
    cdscb "cdscb" 0.0;
    cdscd "cdscd" 0.0;
    cit "cit" 0.0;
    nfactor "nfactor" 1.0;
    tnfactor "tnfactor" 0.0;
    xj "xj" 0.15e-6;
    vsat "vsat" 8e4;
    at "at" 3.3e4;
    a0 "a0" 1.0;
    ags "ags" 0.0;
    a1 "a1" 0.0;
    a2 "a2" 1.0;
    keta "keta" -0.047;
    ketac "ketac" c.keta;
    nsub "nsub" 6e16;
    ndep "ndep" 1.7e17;
    nsd "nsd" 1e20;
    phin "phin" 0.0;
    ngate "ngate" 0.0;
    gamma1 "gamma1" 0.0;
    gamma2 "gamma2" 0.0;
    vbx "vbx" 0.0;
    vbm "vbm" -3.0;
    xt "xt" 1.55e-7;
    vfb "vfb" -1.0;
    k1 "k1" 0.0;
    kt1 "kt1" -0.11;
    kt1l "kt1l" 0.0;
    k2 "k2" 0.0;
    kt2 "kt2" 0.022;
    k3 "k3" 80.0;
    k3b "k3b" 0.0;
    w0 "w0" 2.5e-6;
    lpe0 "lpe0" 1.74e-7;
    lpeb "lpeb" 0.0;
    dvtp0 "dvtp0" 0.0;
    dvtp1 "dvtp1" 0.0;
    dvtp2 "dvtp2" 0.0;
    dvtp3 "dvtp3" 0.0;
    dvtp4 "dvtp4" 0.0;
    dvtp5 "dvtp5" 0.0;
    dvt0 "dvt0" 2.2;
    dvt1 "dvt1" 0.53;
    dvt2 "dvt2" -0.032;
    dvt0w "dvt0w" 0.0;
    dvt1w "dvt1w" 5.3e6;
    dvt2w "dvt2w" -0.032;
    drout "drout" 0.56;
    dsub "dsub" c.drout;
    vth0 "vth0" if c.nmos { 0.7 } else { -0.7 };
    ua "ua" if matches!(c.mobmod, 2 | 6) { 1e-15 } else { 1e-9 };
    ua1 "ua1" 1e-9;
    ub "ub" 1e-19;
    ub1 "ub1" -1e-18;
    uc "uc" if matches!(c.mobmod, 1 | 5) { -0.0465 } else { -0.0465e-9 };
    uc1 "uc1" if matches!(c.mobmod, 1 | 5) { -0.056 } else { -0.056e-9 };
    ud "ud" 0.0;
    ud1 "ud1" 0.0;
    up "up" 0.0;
    lp "lp" 1e-8;
    eu "eu" if c.nmos { 1.67 } else { 1.0 };
    u0 "u0" if c.nmos { 0.067 } else { 0.025 };
    ute "ute" -1.5;
    ucs "ucs" if c.nmos { 1.67 } else { 1.0 };
    ucste "ucste" -4.775e-3;
    voff "voff" -0.08;
    tvoff "tvoff" 0.0;
    minv "minv" 0.0;
    minvcv "minvcv" 0.0;
    fprout "fprout" 0.0;
    pdits "pdits" 0.0;
    pditsd "pditsd" 0.0;
    delta "delta" 0.01;
    rdsw "rdsw" 200.0;
    prwg "prwg" 1.0;
    prwb "prwb" 0.0;
    prt "prt" 0.0;
    eta0 "eta0" 0.08;
    teta0 "teta0" 0.0;
    etab "etab" -0.07;
    pclm "pclm" 1.3;
    pdibl1 "pdiblc1" 0.39;
    pdibl2 "pdiblc2" 0.0086;
    pdiblb "pdiblcb" 0.0;
    pscbe1 "pscbe1" 4.24e8;
    pscbe2 "pscbe2" 1e-5;
    pvag "pvag" 0.0;
    wr "wr" 1.0;
    dwg "dwg" 0.0;
    dwb "dwb" 0.0;
    b0 "b0" 0.0;
    b1 "b1" 0.0;
    alpha0 "alpha0" 0.0;
    alpha1 "alpha1" 0.0;
    beta0 "beta0" 0.0;
    agidl "agidl" 0.0;
    bgidl "bgidl" 2.3e9;
    cgidl "cgidl" 0.5;
    egidl "egidl" 0.8;
    rgidl "rgidl" 1.0;
    kgidl "kgidl" 0.0;
    fgidl "fgidl" 1.0;
    // The source's are the drain's where the card has none (`like`).
    agisl "agisl" 0.0;
    bgisl "bgisl" 0.0;
    cgisl "cgisl" 0.0;
    egisl "egisl" 0.0;
    rgisl "rgisl" 0.0;
    kgisl "kgisl" 0.0;
    fgisl "fgisl" 0.0;
    aigc "aigc" if c.nmos { 1.36e-2 } else { 9.80e-3 };
    bigc "bigc" if c.nmos { 1.71e-3 } else { 7.59e-4 };
    cigc "cigc" if c.nmos { 0.075 } else { 0.03 };
    aigsd "aigsd" if c.nmos { 1.36e-2 } else { 9.80e-3 };
    bigsd "bigsd" if c.nmos { 1.71e-3 } else { 7.59e-4 };
    cigsd "cigsd" if c.nmos { 0.075 } else { 0.03 };
    aigs "aigs" if c.nmos { 1.36e-2 } else { 9.80e-3 };
    bigs "bigs" if c.nmos { 1.71e-3 } else { 7.59e-4 };
    cigs "cigs" if c.nmos { 0.075 } else { 0.03 };
    aigd "aigd" if c.nmos { 1.36e-2 } else { 9.80e-3 };
    bigd "bigd" if c.nmos { 1.71e-3 } else { 7.59e-4 };
    cigd "cigd" if c.nmos { 0.075 } else { 0.03 };
    aigbacc "aigbacc" 1.36e-2;
    bigbacc "bigbacc" 1.71e-3;
    cigbacc "cigbacc" 0.075;
    aigbinv "aigbinv" 1.11e-2;
    bigbinv "bigbinv" 9.49e-4;
    cigbinv "cigbinv" 0.006;
    nigc "nigc" 1.0;
    nigbinv "nigbinv" 3.0;
    nigbacc "nigbacc" 1.0;
    ntox "ntox" 1.0;
    eigbinv "eigbinv" 1.1;
    pigcd "pigcd" 1.0;
    poxedge "poxedge" 1.0;
    lambda "lambda" 0.0;
    vtl "vtl" 2e5;
    xn "xn" 3.0;
    vfbsdoff "vfbsdoff" 0.0;
    tvfbsdoff "tvfbsdoff" 0.0;
    cgsl "cgsl" 0.0;
    cgdl "cgdl" 0.0;
    ckappas "ckappas" 0.6;
    ckappad "ckappad" c.ckappas;
    cf "cf" c.cf;
    clc "clc" 0.1e-6;
    cle "cle" 0.6;
    acde "acde" 1.0;
    moin "moin" 15.0;
    noff "noff" 1.0;
    voffcv "voffcv" 0.0;
    tvoffcv "tvoffcv" 0.0;
    // For the models this doesn't have: accepted, as they do nothing here.
    _vfbcv "vfbcv" -1.0;
    _rsw "rsw" 100.0;
    _rdw "rdw" 100.0;
    _xrcrg1 "xrcrg1" 12.0;
    _xrcrg2 "xrcrg2" 1.0;
    _kvth0we "kvth0we" 0.0;
    _k2we "k2we" 0.0;
    _ku0we "ku0we" 0.0;
}

/// Parameters that only something this refuses or doesn't have would use:
/// `.noise`, the other values of `RDSMOD`, `RGATEMOD`, `RBODYMOD` and
/// `MTRLMOD`, the instance parameters `SA`, `SB` and `SC`, and the choice
/// between models by size. They do nothing in ngspice either without it.
const UNUSED: [&str; 101] = [
    "fnoimod",
    "tnoimod",
    "noia",
    "noib",
    "noic",
    "em",
    "ef",
    "af",
    "kf",
    "lintnoi",
    "tnoia",
    "tnoib",
    "tnoic",
    "rnoia",
    "rnoib",
    "rnoic",
    "ntnoi",
    "idovvds",
    "lmin",
    "lmax",
    "wmin",
    "wmax",
    "rdwmin",
    "rswmin",
    "rshg",
    "xgw",
    "ngcon",
    "gbmin",
    "rbdb",
    "rbpb",
    "rbsb",
    "rbps",
    "rbpd",
    "rbps0",
    "rbpsl",
    "rbpsw",
    "rbpsnf",
    "rbpd0",
    "rbpdl",
    "rbpdw",
    "rbpdnf",
    "rbpbx0",
    "rbpbxl",
    "rbpbxw",
    "rbpbxnf",
    "rbpby0",
    "rbpbyl",
    "rbpbyw",
    "rbpbynf",
    "rbsbx0",
    "rbsby0",
    "rbdbx0",
    "rbdby0",
    "rbsdbxl",
    "rbsdbxw",
    "rbsdbxnf",
    "rbsdbyl",
    "rbsdbyw",
    "rbsdbynf",
    "mtrlcompatmod",
    "eot",
    "vddeot",
    "tempeot",
    "leffeot",
    "weffeot",
    "phig",
    "epsrgate",
    "easub",
    "epsrsub",
    "ni0sub",
    "bg0sub",
    "tbgasub",
    "tbgbsub",
    "saref",
    "sbref",
    "wlod",
    "ku0",
    "kvsat",
    "kvth0",
    "tku0",
    "llodku0",
    "wlodku0",
    "llodvth",
    "wlodvth",
    "lku0",
    "wku0",
    "pku0",
    "lkvth0",
    "wkvth0",
    "pkvth0",
    "stk2",
    "lodk2",
    "steta0",
    "lodeta0",
    "web",
    "wec",
    "scref",
    "xgl",
    "lkvth0we",
    "wkvth0we",
    "pkvth0we",
];

/// Which parameters the card gives, where that matters.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Given {
    k1: bool,
    k2: bool,
    vth0: bool,
    vfb: bool,
    gamma1: bool,
    gamma2: bool,
    vbx: bool,
    ndep: bool,
    pigcd: bool,
}

/// One part of a bulk junction: the bottom's, the sidewall's or the gate
/// edge's.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Junction {
    /// Capacitance at zero bias, its grading and potential.
    c: f64,
    m: f64,
    pb: f64,
    /// Saturation current.
    js: f64,
    /// Trap-assisted tunnelling: its current, emission coefficient with its
    /// temperature coefficient, temperature exponent, and voltage.
    jts: f64,
    njts: f64,
    tnjts: f64,
    xts: f64,
    vts: f64,
}

/// The junctions of one end of the channel.
#[derive(Debug, Clone, Copy, PartialEq)]
struct End {
    parts: [Junction; 3],
    nj: f64,
    xti: f64,
    /// Where the forward and the reverse current turn into straight lines.
    ijth: [f64; 2],
    xjbv: f64,
    bv: f64,
}

/// The parameters of one part of a junction, for the source and the drain,
/// with the defaults of the source's; the drain's default is the source's.
const PARTS: [[[&str; 2]; 9]; 3] = [
    [
        ["cjs", "cjd"],
        ["mjs", "mjd"],
        ["pbs", "pbd"],
        ["jss", "jsd"],
        ["jtss", "jtsd"],
        ["njts", "njtsd"],
        ["tnjts", "tnjtsd"],
        ["xtss", "xtsd"],
        ["vtss", "vtsd"],
    ],
    [
        ["cjsws", "cjswd"],
        ["mjsws", "mjswd"],
        ["pbsws", "pbswd"],
        ["jsws", "jswd"],
        ["jtssws", "jtsswd"],
        ["njtssw", "njtsswd"],
        ["tnjtssw", "tnjtsswd"],
        ["xtssws", "xtsswd"],
        ["vtssws", "vtsswd"],
    ],
    [
        ["cjswgs", "cjswgd"],
        ["mjswgs", "mjswgd"],
        ["pbswgs", "pbswgd"],
        ["jswgs", "jswgd"],
        ["jtsswgs", "jtsswgd"],
        ["njtsswg", "njtsswgd"],
        ["tnjtsswg", "tnjtsswgd"],
        ["xtsswgs", "xtsswgd"],
        ["vtsswgs", "vtsswgd"],
    ],
];

impl End {
    /// The source's junctions, then the drain's.
    fn read(p: &mut Params) -> Result<[End; 2], DeviceError> {
        let mut pair = |[s, d]: [&'static str; 2], default: f64| {
            let source = p.given(s)?.unwrap_or(default);
            Ok::<_, DeviceError>([source, p.given(d)?.unwrap_or(source)])
        };
        let mut parts = [[[0.0; 9]; 3]; 2];
        for (k, keys) in PARTS.iter().enumerate() {
            let defaults = match k {
                0 => [5e-4, 0.5, 1.0, 1e-4],
                1 => [5e-10, 0.33, 1.0, 0.0],
                // The gate edge's capacitance is like the sidewall's.
                _ => [parts[0][1][0], parts[0][1][1], parts[0][1][2], 0.0],
            };
            for (j, &key) in keys.iter().enumerate() {
                let default = match j {
                    0..=3 => defaults[j],
                    5 => 20.0,
                    7 => 0.02,
                    8 => 10.0,
                    _ => 0.0,
                };
                let both = pair(key, default)?;
                for (end, v) in both.into_iter().enumerate() {
                    parts[end][k][j] = v;
                }
            }
        }
        let nj = pair(["njs", "njd"], 1.0)?;
        let xti = pair(["xtis", "xtid"], 3.0)?;
        let forward = pair(["ijthsfwd", "ijthdfwd"], 0.1)?;
        let reverse = pair(["ijthsrev", "ijthdrev"], 0.1)?;
        let xjbv = pair(["xjbvs", "xjbvd"], 1.0)?;
        let bv = pair(["bvs", "bvd"], 10.0)?;
        Ok(std::array::from_fn(|end| End {
            parts: parts[end].map(|[c, m, pb, js, jts, njts, tnjts, xts, vts]| Junction {
                c,
                m,
                pb,
                js,
                jts,
                njts,
                tnjts,
                xts,
                vts,
            }),
            nj: nj[end],
            xti: xti[end],
            ijth: [forward[end], reverse[end]],
            xjbv: xjbv[end],
            bv: bv[end],
        }))
    }

    /// Why these can't be used, if they can't.
    fn check(&self) -> Result<(), &'static str> {
        for j in &self.parts {
            if j.c < 0.0 || !(0.0..1.0).contains(&j.m) {
                return Err(
                    "a junction capacitance must not be negative, and its grading \
                     coefficient must be at least 0 and below 1",
                );
            }
            if j.js < 0.0 {
                return Err("a junction's saturation current must not be negative");
            }
            if j.vts < 0.0 {
                return Err("vtss, vtsd and the like must not be negative");
            }
        }
        if self.nj < 0.1 {
            return Err("njs and njd must be at least 0.1");
        }
        if self.ijth.iter().any(|&i| i < 0.0) || self.xjbv < 0.0 || self.bv < 0.0 {
            return Err("the ijth, xjbv and bv parameters must not be negative");
        }
        Ok(())
    }
}

/// How the diffusions between the gate's fingers are laid out.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Layout {
    geomod: u8,
    /// `PERMOD=1`: a perimeter on the element line includes the gate's edge.
    permod: bool,
    /// Contact to gate, to the end of an isolated diffusion, and to the end of
    /// a merged one, m.
    dmcg: f64,
    dmci: f64,
    dmdg: f64,
}

/// A `.model` card.
#[derive(Debug, Clone, PartialEq)]
pub struct Bsim4Model {
    polarity: Polarity,
    /// °C.
    tnom: Option<f64>,
    sized: Coefficients,
    given: Given,
    mobmod: u8,
    capmod: u8,
    diomod: u8,
    tempmod: u8,
    gidlmod: u8,
    igcmod: u8,
    igbmod: u8,
    cvchargemod: u8,
    /// `BINUNIT=1`: the size terms are per micrometre.
    micrometres: bool,
    /// `PARAMCHK=1`: move some parameters into their range.
    check: bool,
    /// The oxide's thickness: electrical, physical, and at which the
    /// parameters were extracted; and the gate tunnelling's reference.
    toxe: f64,
    toxp: f64,
    toxm: f64,
    toxref: f64,
    epsrox: f64,
    ados: f64,
    bdos: f64,
    voffl: f64,
    voffcvl: f64,
    rdswmin: f64,
    pditsl: f64,
    lambda: bool,
    vtl: bool,
    lc: f64,
    dlcig: [f64; 2],
    gidlclamp: f64,
    cgso: f64,
    cgdo: f64,
    cgbo: f64,
    xpart: f64,
    rsh: f64,
    /// The source's and the drain's.
    ends: [End; 2],
    /// How `CJ` and `PB` change with temperature, of each part.
    tcj: [f64; 3],
    tpb: [f64; 3],
    jtweff: f64,
    layout: Layout,
    length: Shrink,
    length_cv: Shrink,
    width: Shrink,
    width_cv: Shrink,
    /// The junctions' width shrinks like the charges', from its own `DWJ`.
    dwj: f64,
    xl: f64,
    xw: f64,
}

/// `coefficients[to]` where the card gives them, or else `from`'s.
fn like(p: &Params, to: &str, from: [f64; 4], c: &mut [f64; 4]) {
    for (k, prefix) in ["", "l", "w", "p"].iter().enumerate() {
        if !p.has(&format!("{prefix}{to}")) {
            c[k] = from[k];
        }
    }
}

impl Bsim4Model {
    pub fn read(m: &Model, polarity: Polarity) -> Result<Bsim4Model, DeviceError> {
        let mut p = Params::new(m, "BSIM4");
        p.given("level")?;
        if let Some(v) = p.given("version")? {
            if !(4.8..4.9).contains(&v) {
                return Err(p.error(format!("version {v} is not supported (only 4.8)")));
            }
        }
        let tnom = p.given("tnom")?;
        let mobmod = p.choice("mobmod", 0, &[0, 1, 2, 3, 4, 5, 6])?;
        let capmod = p.choice("capmod", 2, &[1, 2])?;
        let diomod = p.choice("diomod", 1, &[0, 1, 2])?;
        let tempmod = p.choice("tempmod", 0, &[0, 1, 2, 3])?;
        let gidlmod = p.choice("gidlmod", 0, &[0, 1])?;
        let igcmod = p.choice("igcmod", 0, &[0, 1, 2])?;
        let igbmod = p.choice("igbmod", 0, &[0, 1])?;
        let cvchargemod = p.choice("cvchargemod", 0, &[0, 1])?;
        let micrometres = p.choice("binunit", 1, &[0, 1])? == 1;
        let check = p.choice("paramchk", 1, &[0, 1])? == 1;
        let permod = p.choice("permod", 1, &[0, 1])? == 1;
        let geomod = p.choice("geomod", 0, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])?;
        for key in [
            "rdsmod", "rgatemod", "rbodymod", "trnqsmod", "acnqsmod", "mtrlmod", "wpemod",
        ] {
            p.choice(key, 0, &[0])?;
        }
        for key in UNUSED {
            p.given(key)?;
        }
        for key in ["lk2we", "wk2we", "pk2we", "lku0we", "wku0we", "pku0we"] {
            p.given(key)?;
        }

        // Of the electrical and the physical thickness, one gives the other.
        let dtox = p.given("dtox")?.unwrap_or(0.0);
        let (e, ph) = (p.positive("toxe")?, p.positive("toxp")?);
        let (toxe, toxp) = match (e, ph) {
            (Some(e), None) => (e, e - dtox),
            (None, Some(ph)) => (ph + dtox, ph),
            (e, ph) => (e.unwrap_or(30e-10), ph.unwrap_or(30e-10)),
        };
        if toxe <= 0.0 || toxp <= 0.0 {
            return Err(p.error(format!(
                "dtox leaves an oxide of {toxe:e} m, physically {toxp:e} m"
            )));
        }
        let epsrox = p.positive("epsrox")?.unwrap_or(3.9);
        let coxe = epsrox * EPS_0 / toxe;
        let given = Given {
            k1: p.has("k1"),
            k2: p.has("k2"),
            vth0: p.has("vth0") || p.has("vtho"),
            vfb: p.has("vfb"),
            gamma1: p.has("gamma1"),
            gamma2: p.has("gamma2"),
            vbx: p.has("vbx"),
            ndep: p.has("ndep"),
            pigcd: p.has("pigcd"),
        };
        let defaults = Defaults {
            nmos: polarity == Polarity::N,
            mobmod,
            cf: 2.0 * epsrox * EPS_0 / PI * (1.0 + 0.4e-6 / toxe).ln(),
            keta: p.given("keta")?.unwrap_or(-0.047),
            drout: p.given("drout")?.unwrap_or(0.56),
            ckappas: p.given("ckappas")?.unwrap_or(0.6),
        };
        let mut s = Coefficients::read(&mut p, &defaults)?;
        for (k, key) in ["vtho", "lvtho", "wvtho", "pvtho"].into_iter().enumerate() {
            if let Some(v) = p.given(key)? {
                s.vth0[k] = v;
            }
        }
        // A doping in 1/m³ is taken as such.
        for (c, above) in [
            (&mut s.ndep, 1e20),
            (&mut s.nsd, 1e23),
            (&mut s.ngate, 1e23),
        ] {
            for c in c.iter_mut().filter(|c| **c > above) {
                *c *= 1e-6;
            }
        }
        like(&p, "ketac", s.keta, &mut s.ketac);
        like(&p, "agisl", s.agidl, &mut s.agisl);
        like(&p, "bgisl", s.bgidl, &mut s.bgisl);
        like(&p, "cgisl", s.cgidl, &mut s.cgisl);
        like(&p, "egisl", s.egidl, &mut s.egisl);
        like(&p, "rgisl", s.rgidl, &mut s.rgisl);
        like(&p, "kgisl", s.kgidl, &mut s.kgisl);
        like(&p, "fgisl", s.fgidl, &mut s.fgisl);
        // AIGSD, where given, is for both ends; without any of the three its
        // size terms still are.
        for (keys, both, source, drain) in [
            (["aigsd", "aigs", "aigd"], s.aigsd, &mut s.aigs, &mut s.aigd),
            (["bigsd", "bigs", "bigd"], s.bigsd, &mut s.bigs, &mut s.bigd),
            (["cigsd", "cigs", "cigd"], s.cigsd, &mut s.cigs, &mut s.cigd),
        ] {
            if p.has(keys[0]) || !(p.has(keys[1]) || p.has(keys[2])) {
                (*source, *drain) = (both, both);
            }
        }

        let ends = End::read(&mut p)?;
        for end in &ends {
            end.check().map_err(|why| p.error(why.into()))?;
        }
        let xpart = p.given("xpart")?.unwrap_or(0.0);
        if xpart < 0.0 {
            // ngspice then has no charges at all.
            return Err(p.error("a negative xpart is not supported".into()));
        }
        let toxm = p.positive("toxm")?.unwrap_or(toxe);
        let toxref = p.positive("toxref")?.unwrap_or(30e-10);
        let rsh = p.non_negative("rsh")?.unwrap_or(0.0);
        let pditsl = p.non_negative("pditsl")?.unwrap_or(0.0);
        let jtweff = p.non_negative("jtweff")?.unwrap_or(0.0);
        let mut get = |key: &'static str, default: f64| Ok(p.given(key)?.unwrap_or(default));
        let lint = get("lint", 0.0)?;
        let length = Shrink {
            int: lint,
            l: get("ll", 0.0)?,
            ln: get("lln", 1.0)?,
            w: get("lw", 0.0)?,
            wn: get("lwn", 1.0)?,
            wl: get("lwl", 0.0)?,
        };
        let length_cv = Shrink {
            int: get("dlc", lint)?,
            l: get("llc", length.l)?,
            w: get("lwc", length.w)?,
            wl: get("lwlc", length.wl)?,
            ..length
        };
        let int = get("wint", 0.0)?;
        let width = Shrink {
            int,
            l: get("wl", 0.0)?,
            ln: get("wln", 1.0)?,
            w: get("ww", 0.0)?,
            wn: get("wwn", 1.0)?,
            wl: get("wwl", 0.0)?,
        };
        let width_cv = Shrink {
            int: get("dwc", int)?,
            l: get("wlc", width.l)?,
            w: get("wwc", width.w)?,
            wl: get("wwlc", width.wl)?,
            ..width
        };
        let dwj = get("dwj", width_cv.int)?;
        let dlcig = get("dlcig", lint)?;
        // (Negative ones would turn the current around; ngspice takes 0 too.)
        let dlcig = [dlcig, get("dlcigd", dlcig)?].map(|l| l.max(0.0));
        let dmcg = get("dmcg", 0.0)?;
        let dmcgt = get("dmcgt", 0.0)?;
        let layout = Layout {
            geomod,
            permod,
            dmcg: dmcg - dmcgt,
            dmci: get("dmci", dmcg)?,
            dmdg: get("dmdg", 0.0)? - dmcgt,
        };
        let tcj = [get("tcj", 0.0)?, get("tcjsw", 0.0)?, get("tcjswg", 0.0)?];
        let tpb = [get("tpb", 0.0)?, get("tpbsw", 0.0)?, get("tpbswg", 0.0)?];
        let (xl, xw) = (get("xl", 0.0)?, get("xw", 0.0)?);
        let (ados, bdos) = (get("ados", 1.0)?, get("bdos", 1.0)?);
        let (voffl, voffcvl) = (get("voffl", 0.0)?, get("voffcvl", 0.0)?);
        let rdswmin = get("rdswmin", 0.0)?;
        let lc = get("lc", 5e-9)?;
        let gidlclamp = get("gidlclamp", -1e-5)?;
        // An overlap comes from DLC where the card gives that, or else from
        // the junction's depth.
        let dlc = p.has("dlc").then_some(length_cv.int).filter(|&d| d > 0.0);
        let overlap = |low: f64| match dlc {
            Some(dlc) => dlc * coxe - low,
            None => 0.6 * s.xj[0] * coxe,
        };
        let new = Bsim4Model {
            polarity,
            tnom,
            given,
            mobmod,
            capmod,
            diomod,
            tempmod,
            gidlmod,
            igcmod,
            igbmod,
            cvchargemod,
            micrometres,
            check,
            toxe,
            toxp,
            toxm,
            toxref,
            epsrox,
            ados,
            bdos,
            voffl,
            voffcvl,
            rdswmin,
            pditsl,
            lambda: p.has("lambda") && s.lambda[0] > 0.0,
            vtl: p.has("vtl") && s.vtl[0] > 0.0,
            lc: lc.max(0.0),
            dlcig,
            gidlclamp,
            cgso: p.given("cgso")?.unwrap_or(overlap(s.cgsl[0])),
            cgdo: p.given("cgdo")?.unwrap_or(overlap(s.cgdl[0])),
            cgbo: p.given("cgbo")?.unwrap_or(2.0 * width_cv.int * coxe),
            xpart,
            rsh,
            ends,
            tcj,
            tpb,
            jtweff,
            layout,
            length,
            length_cv,
            width,
            width_cv,
            dwj,
            xl,
            xw,
            sized: s,
        };
        p.finish()?;
        Ok(new)
    }

    /// The transistor of this geometry (ngspice's `b4temp.c`); see
    /// [`Card::at`].
    fn transistor(&self, g: &Geometry, t: f64, tnom: f64, gmin: f64) -> Result<Bsim4, String> {
        let sign = self.polarity.sign();
        let nmos = self.polarity == Polarity::N;
        let nf = g.fingers.nf;
        let (toxe, toxp) = (self.toxe, self.toxp);
        let eps_ox = self.epsrox * EPS_0;
        let (coxe, coxp) = (eps_ox / toxe, eps_ox / toxp);
        let ratio = t / tnom;
        let rise = t - tnom;
        let vtm0 = K_OVER_Q * tnom;
        let vtm = K_OVER_Q * t;
        let gap = |t: f64| 1.16 - 7.02e-4 * t * t / (t + 1108.0);
        let eg0 = gap(tnom);
        let ni = 1.45e10
            * (tnom / 300.15)
            * (tnom / 300.15).sqrt()
            * (21.5565981 - eg0 / (2.0 * vtm0)).exp();
        let factor1 = (EPS_SI / eps_ox * toxe).sqrt();

        // The effective dimensions of one finger.
        let (l, w) = (g.l + self.xl, g.w / nf + self.xw);
        let leff = l - 2.0 * self.length.at(l, w);
        let weff = w - 2.0 * self.width.at(l, w);
        let leff_cv = l - 2.0 * self.length_cv.at(l, w);
        let weff_cv = w - 2.0 * self.width_cv.at(l, w);
        let junction_width = Shrink {
            int: self.dwj,
            ..self.width_cv
        };
        let weff_cj = w - 2.0 * junction_width.at(l, w);
        for (name, v) in [
            ("length", leff),
            ("width", weff),
            ("length for charges", leff_cv),
            ("width for charges", weff_cv),
            ("width for the junctions", weff_cj),
        ] {
            if v.is_nan() || v <= 0.0 {
                return Err(format!("the effective channel {name} is {v:e} m"));
            }
        }
        let unit = if self.micrometres { 1e-6 } else { 1.0 };
        let mut s = self
            .sized
            .at([unit / leff, unit / weff, unit * unit / (leff * weff)]);

        // What changes with temperature.
        let t0 = ratio - 1.0;
        s.ucs = (s.ucs * ratio.powf(s.ucste)).max(0.0);
        s.eu = s.eu.max(0.0);
        let scale = |v: f64, change: f64| match self.tempmod {
            0 => v + change * t0,
            3 => v * ratio.powf(change),
            _ => v * (1.0 + change * rise),
        };
        s.ua = scale(s.ua, s.ua1);
        s.ub = scale(s.ub, s.ub1);
        s.uc = scale(s.uc, s.uc1);
        s.ud = scale(s.ud, s.ud1);
        let width_power = (weff_cj * 1e6).powf(s.wr);
        let (vsat, mut rds0, mut rdswmin);
        if self.tempmod == 0 {
            vsat = s.vsat - s.at * t0;
            rds0 = (s.rdsw + s.prt * t0) / width_power;
            rdswmin = (self.rdswmin + s.prt * t0) / width_power;
        } else {
            vsat = s.vsat * (1.0 - s.at * rise);
            let factor = 1.0 + s.prt * rise;
            rds0 = s.rdsw * factor / width_power;
            rdswmin = self.rdswmin * factor / width_power;
        }
        if s.u0 > 1.0 {
            // Given in cm²/(V s).
            s.u0 /= 1e4;
        }
        let u0 = s.u0 * (1.0 - s.up * (-leff / s.lp).exp()) * ratio.powf(s.ute);
        s.vfbsdoff *= 1.0 + s.tvfbsdoff * rise;
        s.voff *= 1.0 + s.tvoff * rise;
        s.nfactor += s.tnfactor * rise / tnom;
        s.voffcv *= 1.0 + s.tvoffcv * rise;
        s.eta0 += s.teta0 * rise / tnom;

        if !self.given.ndep && self.given.gamma1 {
            let t0 = s.gamma1 * coxe;
            s.ndep = 3.01248e22 * t0 * t0;
        }
        for (ok, what) in [
            (s.lpe0 >= -leff, "lpe0 is below minus the channel length"),
            (s.lpeb >= -leff, "lpeb is below minus the channel length"),
            (s.ndep > 0.0, "ndep isn't positive"),
            (s.nsub > 0.0, "nsub isn't positive"),
            (s.nsd > 0.0, "nsd isn't positive"),
            ((0.0..=1e25).contains(&s.ngate), "ngate is out of range"),
            (s.xj > 0.0, "xj isn't positive"),
            (s.dvt1 >= 0.0, "dvt1 is negative"),
            (s.dvt1w >= 0.0, "dvt1w is negative"),
            (s.w0 != -weff, "w0 is minus the channel width"),
            (s.dsub >= 0.0, "dsub is negative"),
            (s.b1 != -weff, "b1 is minus the channel width"),
            (u0 > 0.0, "u0 isn't positive at this temperature"),
            (s.delta >= 0.0, "delta is negative"),
            (vsat > 0.0, "vsat isn't positive at this temperature"),
            (s.pclm > 0.0, "pclm isn't positive"),
            (s.drout >= 0.0, "drout is negative"),
            (s.fprout >= 0.0, "fprout is negative"),
            (s.pdits >= 0.0, "pdits is negative"),
            (s.clc >= 0.0, "clc is negative"),
            (
                self.igbmod == 0 || (s.nigbinv > 0.0 && s.nigbacc > 0.0),
                "nigbinv or nigbacc isn't positive",
            ),
            (
                self.igcmod == 0 || (s.nigc > 0.0 && s.poxedge > 0.0 && s.pigcd > 0.0),
                "nigc, poxedge or pigcd isn't positive",
            ),
        ] {
            if !ok {
                return Err(format!(
                    "the BSIM4 model doesn't hold for this size: {what}"
                ));
            }
        }
        s.ckappas = s.ckappas.max(0.02);
        s.ckappad = s.ckappad.max(0.02);
        let (mut cgso, mut cgdo, mut cgbo) = (self.cgso, self.cgdo, self.cgbo);
        if self.check {
            if s.a2 < 0.01 {
                s.a2 = 0.01;
            } else if s.a2 > 1.0 {
                (s.a2, s.a1) = (1.0, 0.0);
            }
            s.prwg = s.prwg.max(0.0);
            rds0 = if s.rdsw < 0.0 { 0.0 } else { rds0.max(0.0) };
            rdswmin = rdswmin.max(0.0);
            (cgso, cgdo, cgbo) = (cgso.max(0.0), cgdo.max(0.0), cgbo.max(0.0));
        }
        if rds0 < 0.0 || rdswmin < 0.0 {
            return Err(format!(
                "RDSW and RDSWMIN come to {rds0:e} and {rdswmin:e} ohms; neither may be negative"
            ));
        }

        let phi = vtm0 * (s.ndep / ni).ln() + s.phin + 0.4;
        if phi.is_nan() || phi <= 0.0 {
            return Err(format!(
                "ndep ({:e} per cm³) and phin give no surface potential",
                s.ndep
            ));
        }
        let sqrt_phi = phi.sqrt();
        let doping = s.ndep * 1e6;
        let xdep0 = (2.0 * EPS_SI / (CHARGE * doping)).sqrt() * sqrt_phi;
        let vbi = vtm0 * (s.nsd * s.ndep / (ni * ni)).ln();
        let vfbsd = if s.ngate > 0.0 {
            vtm0 * (s.ngate / s.nsd).ln()
        } else {
            0.0
        };
        s.acde *= (s.ndep / 2e16).powf(-0.25);
        if self.given.k1 || self.given.k2 {
            if !self.given.k1 {
                s.k1 = 0.53;
            }
            if !self.given.k2 {
                s.k2 = -0.0186;
            }
        } else {
            if !self.given.vbx {
                s.vbx = phi - 7.7348e-4 * s.ndep * s.xt * s.xt;
            }
            s.vbx = -s.vbx.abs();
            s.vbm = -s.vbm.abs();
            if !self.given.gamma1 {
                s.gamma1 = 5.753e-12 * s.ndep.sqrt() / coxe;
            }
            if !self.given.gamma2 {
                s.gamma2 = 5.753e-12 * s.nsub.sqrt() / coxe;
            }
            let t0 = s.gamma1 - s.gamma2;
            let t1 = (phi - s.vbx).sqrt() - sqrt_phi;
            let t2 = (phi * (phi - s.vbm)).sqrt() - phi;
            s.k2 = t0 * t1 / (2.0 * t2 + s.vbm);
            s.k1 = s.gamma2 - 2.0 * s.k2 * (phi - s.vbm).sqrt();
        }
        if !self.given.vfb {
            s.vfb = if self.given.vth0 {
                sign * s.vth0 - phi - s.k1 * sqrt_phi
            } else {
                -1.0
            };
        }
        if !self.given.vth0 {
            s.vth0 = sign * (s.vfb + phi + s.k1 * sqrt_phi);
        }
        let mut vbsc = -30.0;
        if s.k2 < 0.0 {
            let t0 = 0.5 * s.k1 / s.k2;
            vbsc = (0.9 * (phi - t0 * t0)).clamp(-30.0, -3.0);
        }
        let vbsc = vbsc.min(s.vbm);
        let k1ox = s.k1 * toxe / self.toxm;

        let t1 = (EPS_SI / eps_ox * toxe * xdep0).sqrt();
        let theta0vb0 = short_channel(s.dsub * leff / t1);
        let theta_rout = s.pdibl1 * short_channel(s.drout * leff / t1) + s.pdibl2;

        // The flat-band voltage of the charge equations, at zero bias.
        let v0 = vbi - phi;
        let lt = factor1 * xdep0.sqrt();
        let narrow = s.dvt0w * short_channel(s.dvt1w * weff * leff / lt) * v0;
        let theta0 = short_channel(s.dvt1 * leff / lt);
        let t3 = if self.tempmod < 2 {
            (s.kt1 + s.kt1l / leff) * (ratio - 1.0)
        } else {
            -s.kt1 * (ratio - 1.0)
        };
        let vth0 = sign * s.vth0 + sign * g.delvto;
        let vfbzb = vth0 - narrow - s.dvt0 * theta0 * v0
            + s.k3 * (toxe * phi / (weff + s.w0))
            + k1ox * ((1.0 + s.lpe0 / leff).sqrt() - 1.0) * sqrt_phi
            + t3
            - phi
            - s.k1 * sqrt_phi;
        let vfb = s.vfb + sign * g.delvto;
        let above = vth0 - vfb - phi;

        let cdep0 = (CHARGE * EPS_SI * doping / 2.0 / phi).sqrt();
        let mstar = 0.5 + s.minv.atan() / PI;
        let voffcbn = s.voff + self.voffl / leff;
        // For MOBMOD 3: the gate overdrive at the threshold.
        let n0 =
            above_zero(((s.nfactor * EPS_SI / xdep0 + s.cdsc * theta0 + s.cit) / coxe).into()).v;
        let t0 = n0 * vtm;
        let vgsteff_vth = {
            let e = (voffcbn / t0).clamp(-EXP_THRESHOLD, EXP_THRESHOLD).exp();
            t0 * 2f64.ln() / (mstar + n0 * e * coxe / cdep0)
        };

        // Tunnelling through the gate: the prefactors and exponents.
        let (a, b) = if nmos {
            (4.97232e-7, 7.45669e11)
        } else {
            (3.42537e-7, 1.16645e12)
        };
        let tox_ratio = |tox: f64| (s.ntox * (self.toxref / tox).ln()).exp() / (tox * tox);
        let edge = toxe * s.poxedge;
        let tunnel = Tunnel {
            channel: (a * weff * leff * tox_ratio(toxe), -b * toxe),
            source: (a * weff * self.dlcig[0] * tox_ratio(edge), -b * edge),
            drain: (a * weff * self.dlcig[1] * tox_ratio(edge), -b * edge),
            bulk: (
                4.97232e-7 * weff * leff * tox_ratio(toxe),
                -7.45669e11 * toxe,
            ),
        };

        let size = self.diffusions(g, weff_cj);
        let gate_edge = weff_cj * nf;
        let traps = 1.0 + (self.jtweff / weff_cj).sqrt();
        let ends = [0, 1].map(|k| {
            let (end, [area, perimeter]) = (&self.ends[k], size[k]);
            let sizes = [area, perimeter, gate_edge];
            // Without a diffusion, the gate's edge doesn't count.
            let is = if area <= 0.0 && perimeter <= 0.0 {
                0.0
            } else {
                let growth = if t == tnom {
                    1.0
                } else {
                    ((eg0 / vtm0 - gap(t) / vtm + end.xti * ratio.ln()) / end.nj).exp()
                };
                let js: f64 = end.parts.iter().zip(sizes).map(|(j, x)| j.js * x).sum();
                js * growth
            };
            let mut n = 0;
            let traps = end.parts.map(|j| {
                n += 1;
                let size = sizes[n - 1] * if n == 3 { traps } else { 1.0 };
                let i = j.jts * size * bounded_exp(j.xts * eg0 / vtm * (ratio - 1.0));
                (i, vtm0 * j.njts * (1.0 + j.tnjts * (ratio - 1.0)), j.vts)
            });
            let mut n = 0;
            let caps = end.parts.map(|j| {
                n += 1;
                Part {
                    c: (1.0 + self.tcj[n - 1] * rise).max(0.0) * j.c * sizes[n - 1],
                    m: if self.check { j.m.min(0.99) } else { j.m },
                    pb: (j.pb.max(0.1) - self.tpb[n - 1] * rise).max(0.01),
                }
            });
            (
                Diode::new(
                    self.diomod,
                    is,
                    end.nj * vtm,
                    end.ijth,
                    end.xjbv,
                    end.bv,
                    traps,
                ),
                caps,
            )
        });

        Ok(Bsim4 {
            m: g.m,
            nf,
            gmin,
            mobmod: self.mobmod,
            capmod: self.capmod,
            tempmod: self.tempmod,
            gidlmod: self.gidlmod,
            igcmod: self.igcmod,
            igbmod: self.igbmod,
            cvchargemod: self.cvchargemod,
            xpart: self.xpart,
            pigcd: self.given.pigcd,
            lambda: self.lambda,
            tfactor: self.vtl.then(|| {
                let t0 = leff / (s.xn * leff + self.lc);
                (1.0 - t0) / (1.0 + t0)
            }),
            toxe,
            toxp,
            coxe,
            coxp,
            ados: self.ados,
            bdos: self.bdos,
            pditsl: self.pditsl,
            gidlclamp: self.gidlclamp,
            factor1,
            vtm,
            vtm0,
            temp_ratio: ratio - 1.0,
            leff,
            weff,
            leff_cv,
            weff_cv,
            weff_cj,
            abulk_cv: 1.0 + (s.clc / leff_cv).powf(s.cle),
            u0: u0 * g.mulu0,
            vsat,
            rds0,
            rdswmin,
            cgso: (cgso + s.cf) * weff_cv,
            cgdo: (cgdo + s.cf) * weff_cv,
            cgbo: cgbo * leff_cv * nf,
            phi,
            sqrt_phi,
            xdep0,
            litl: (3.0 * 3.9 / self.epsrox * s.xj * toxe).sqrt(),
            vbi,
            cdep0,
            ldeb: (EPS_SI * vtm0 / (CHARGE * doping)).sqrt() / 3.0,
            vbsc,
            vth0,
            vfb,
            vfbzb,
            vfbsd,
            vtfbphi1: (if nmos { 2.0 } else { 2.5 } * above).max(0.0),
            vtfbphi2: (4.0 * above).max(0.0),
            k1ox,
            k2ox: s.k2 * toxe / self.toxm,
            theta0vb0,
            theta_rout,
            mstar,
            mstar_cv: 0.5 + s.minvcv.atan() / PI,
            voffcbn,
            voffcbn_cv: s.voffcv + self.voffcvl / leff,
            vgsteff_vth,
            dvtp2: s.dvtp5 + s.dvtp2 * bounded_exp(-s.dvtp3 * leff.ln()),
            tunnel,
            source: ends[0].0,
            drain: ends[1].0,
            source_caps: ends[0].1,
            drain_caps: ends[1].1,
            s,
        })
    }

    /// The area and the perimeter without the gate's edge, of the source and
    /// the drain (ngspice's `b4geo.c`).
    fn diffusions(&self, g: &Geometry, width: f64) -> [[f64; 2]; 2] {
        let Layout {
            permod,
            dmcg,
            dmci,
            dmdg,
            ..
        } = self.layout;
        let Fingers { nf, min, geomod } = g.fingers;
        let geomod = geomod.unwrap_or(self.layout.geomod);
        let isolated = [(dmcg + dmci) * width, 2.0 * (dmcg + dmci) + width];
        let shared = [dmcg * width, 2.0 * dmcg];
        let merged = [dmdg * width, 2.0 * dmdg];
        // How many diffusions of each end are at the outside and between two
        // gates; one of the latter counts for both.
        let outside = match (nf % 2.0 != 0.0, min) {
            (true, _) => [1.0, 1.0],
            (false, true) => [0.0, 2.0],
            (false, false) => [2.0, 0.0],
        };
        let kinds = match geomod {
            0 => [isolated, isolated],
            1 => [isolated, shared],
            2 => [shared, isolated],
            3 => [shared, shared],
            4 => [isolated, merged],
            5 => [shared, merged],
            6 => [merged, isolated],
            7 => [merged, shared],
            8 => [merged, merged],
            // One end has an isolated diffusion, whatever the number.
            9 => [isolated, shared],
            _ => [shared, isolated],
        };
        let outside = match geomod {
            0..=8 => outside,
            _ => [1.0, 1.0],
        };
        let given = [[g.as_, g.ps], [g.ad, g.pd]];
        std::array::from_fn(|end| {
            std::array::from_fn(|k| match given[end][k] {
                Some(x) if k == 1 && permod && x > 0.0 => (x - width * nf).max(0.0),
                Some(x) => x,
                None => {
                    let n = outside[end];
                    (n * kinds[end][k] + (nf - n).max(0.0) * shared[k]).max(0.0)
                }
            })
        })
    }
}

/// [`crate::bounded_exp`] of a constant.
fn bounded_exp(x: f64) -> f64 {
    crate::bounded_exp(x.into()).v
}

/// [`crate::short_channel`] of a constant.
fn short_channel(x: f64) -> f64 {
    crate::short_channel(x.into()).v
}

impl Card for Bsim4Model {
    fn tnom(&self) -> Option<f64> {
        self.tnom
    }

    /// Only an end whose number of squares is given has a resistance.
    fn series(&self, nrd: Option<f64>, nrs: Option<f64>) -> [f64; 2] {
        [nrd, nrs].map(|n| self.rsh * n.unwrap_or(0.0))
    }

    fn has_fingers(&self) -> bool {
        true
    }

    fn at(&self, g: &Geometry, t: f64, tnom: f64, gmin: f64) -> Result<Box<dyn Compact>, String> {
        Ok(Box::new(self.transistor(g, t, tnom, gmin)?))
    }
}
