//! The one operator a serving unit executes: `served_operator` in the Python reference.
use crate::json::{integer, Json, Res};
use std::collections::BTreeMap;

const DENSE: &str = "dense";
const ROUTED: &str = "routed_moe";
const ROLE_AXES: [(&str, u8); 6] = [
    ("w1", 0),
    ("w3", 0),
    ("w2", 1),
    ("gate_proj", 0),
    ("up_proj", 0),
    ("down_proj", 1),
];

/// The tensor-parallel cut axis of a member's role spelling, if it has one.
fn axis(name: &str) -> Option<u8> {
    let leaf = name.rsplit_once('.').map_or(name, |(_, leaf)| leaf);
    ROLE_AXES
        .iter()
        .find(|(role, _)| *role == leaf)
        .map(|(_, axis)| *axis)
}

type Member<'a> = (&'a str, u64, u64);

/// Rank-local shapes, cut on the intermediate axis of routed members, or the sources unchanged.
fn rank_local<'a>(members: &[Member<'a>], tp: u64) -> Res<Vec<Member<'a>>> {
    let routed = members.iter().filter(|m| axis(m.0).is_some()).count();
    if routed == 0 {
        return Ok(members.to_vec());
    }
    if routed != members.len() {
        return Err("a unit mixes routed members with members that carry no role".to_owned());
    }
    let cut = |extent: u64| {
        if extent.is_multiple_of(tp) {
            Ok(extent / tp)
        } else {
            Err("extent not divisible".to_owned())
        }
    };
    members
        .iter()
        .map(|&(name, n, k)| match axis(name) {
            Some(0) => Ok((name, cut(n)?, k)),
            _ => Ok((name, n, cut(k)?)),
        })
        .collect()
}

pub fn served_operator(structure: &str, tp: u64, members: &[(&str, Vec<u64>)]) -> Res<String> {
    if members.is_empty() || tp == 0 {
        return Err("no members".to_owned());
    }
    if tp > 1 && members.iter().any(|m| axis(m.0).is_none()) {
        return Err("a member carries no role spelling".to_owned());
    }
    let two_d = members
        .iter()
        .map(|(name, shape)| match shape.as_slice() {
            [n, k] => Ok((*name, *n, *k)),
            _ => Err("every member of a served GEMM must be 2-D".to_owned()),
        })
        .collect::<Res<Vec<Member>>>()?;
    let local = rank_local(&two_d, tp)?;
    if structure == DENSE {
        if let [(_, n, k)] = local.as_slice() {
            return Ok(format!("{n}x{k}"));
        }
        if !local.iter().all(|m| axis(m.0) == Some(0)) {
            return Err("members do not compose as fused column-parallel siblings".to_owned());
        }
        let widths: Vec<u64> = local.iter().map(|m| m.2).collect();
        let width = widths.first().copied().ok_or("no members")?;
        if widths.iter().any(|w| *w != width) {
            return Err("fused siblings disagree on input extent".to_owned());
        }
        let rows: u128 = local.iter().map(|m| u128::from(m.1)).sum();
        return Ok(format!("{rows}x{width}"));
    }
    if structure != ROUTED {
        return Err("unknown structure".to_owned());
    }
    let mut experts: BTreeMap<&str, BTreeMap<&str, (u64, u64)>> = BTreeMap::new();
    for &(name, n, k) in &local {
        let (prefix, leaf) = name
            .rsplit_once('.')
            .ok_or("a routed member has no expert prefix")?;
        experts.entry(prefix).or_default().insert(leaf, (n, k));
    }
    let mut stacks = Vec::new();
    for roles in experts.values() {
        let pick = |a: &str, b: &str| roles.get(a).or_else(|| roles.get(b)).copied();
        let (Some(gate), Some(up), Some(down)) = (
            pick("gate_proj", "w1"),
            pick("up_proj", "w3"),
            pick("down_proj", "w2"),
        ) else {
            return Err("expert lacks one of gate, up, down".to_owned());
        };
        if roles.len() != 3 || gate != up || gate.1 != down.0 || gate.0 != down.1 {
            return Err("expert is not one [gate|up] -> down block".to_owned());
        }
        if !stacks.contains(&gate) {
            stacks.push(gate);
        }
    }
    match stacks.as_slice() {
        [(inter, hidden)] => Ok(format!(
            "E{}:w13={}x{hidden}:w2={hidden}x{inter}",
            experts.len(),
            2 * u128::from(*inter)
        )),
        _ => Err("experts disagree on their geometry".to_owned()),
    }
}

/// One unit of a batch request; a unit the reference would refuse answers `None`.
pub fn derive(structure: &Json, tp: u64, members: &Json) -> Option<String> {
    let (Json::Str(structure), Json::Obj(items)) = (structure, members) else {
        return None;
    };
    let parsed = items
        .iter()
        .map(|(name, dims)| {
            let Json::Arr(dims) = dims else {
                return Err("dims".to_owned());
            };
            let dims = dims
                .iter()
                .map(|d| integer(d, "dim", 1))
                .collect::<Res<Vec<u64>>>()?;
            Ok((name.as_str(), dims))
        })
        .collect::<Res<Vec<(&str, Vec<u64>)>>>()
        .ok()?;
    served_operator(structure, tp, &parsed).ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn run(structure: &str, tp: u64, members: &[(&str, &[u64])]) -> Res<String> {
        let members: Vec<(&str, Vec<u64>)> =
            members.iter().map(|(n, s)| (*n, s.to_vec())).collect();
        served_operator(structure, tp, &members)
    }

    #[test]
    fn dense_single_and_fused() {
        assert_eq!(run("dense", 1, &[("a.q_proj", &[8, 4])]).unwrap(), "8x4");
        let gate_up = [("l.gate_proj", &[6u64, 4][..]), ("l.up_proj", &[6, 4])];
        assert_eq!(run("dense", 2, &gate_up).unwrap(), "6x4");
        assert!(run("dense", 1, &[("a.q", &[8, 4]), ("a.k", &[8, 4])]).is_err());
        assert!(run("dense", 2, &[("a.q", &[8, 4])]).is_err());
        assert!(run("dense", 1, &[("a.q", &[8, 4, 1])]).is_err());
    }

    #[test]
    fn routed_stack() {
        let mut m = Vec::new();
        for e in 0..3 {
            m.push((format!("x.{e}.gate_proj"), [16u64, 8]));
            m.push((format!("x.{e}.up_proj"), [16, 8]));
            m.push((format!("x.{e}.down_proj"), [8, 16]));
        }
        let members: Vec<(&str, Vec<u64>)> =
            m.iter().map(|(n, s)| (n.as_str(), s.to_vec())).collect();
        assert_eq!(
            served_operator("routed_moe", 2, &members).unwrap(),
            "E3:w13=16x8:w2=8x8"
        );
        assert!(served_operator("routed_moe", 3, &members).is_err());
        assert!(served_operator("routed_moe", 1, &members[..2]).is_err());
    }
}
