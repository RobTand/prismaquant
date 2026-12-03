//! Exact fused-group fold of `prismaquant.allocator_candidates._legacy_fused_frontier`.
//!
//! The fold takes one menu of `(bytes, cost, format)` rows per group member and
//! builds the group's options member by member. Each step reduces the member
//! menu, forms the cross product with the frontier so far, and reduces that.
//! In Pareto mode a reduction is a stable sort on `(bytes, cost)` that keeps a
//! row only when its cost is strictly below every cost before it. In sorted
//! mode it is a stable sort on `(bytes, cost, formats)` that keeps every row.
//! The pair order, the sort keys, the float sums and the tie rule are those
//! of the Python reference, so both produce the same rows in the same order.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::io::Write;

pub const REQUEST: &str = "prismaquant.alloc_candidates.fold.request.v1";
pub const RESULT: &str = "prismaquant.alloc_candidates.fold.result.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub pareto: bool,
    pub max_pairs: u64,
    pub menus: Vec<Vec<(i64, f64, String)>>,
}

/// The fold's result. `picks` is column-major: member `j` chose rows
/// `picks[j * rows..(j + 1) * rows]`, as indices into that member's menu.
#[derive(Debug, PartialEq)]
pub struct Fold {
    pub members: usize,
    pub sizes: Vec<usize>,
    /// `[frontier rows, reduced member rows]` of the step whose cross product
    /// is larger than `max_pairs`. The caller raises its guard error.
    pub refused: Option<[usize; 2]>,
    /// Why the fold left its domain: a byte total outside `i64` or a cost
    /// total that is not finite. Python's integers and floats go on where
    /// these do not, so the caller runs its Python fold instead.
    pub declined: Option<String>,
    pub bytes: Vec<i64>,
    pub costs: Vec<f64>,
    pub picks: Vec<u32>,
}

#[derive(Serialize)]
struct Header<'a> {
    schema: &'static str,
    sizes: &'a [usize],
    refused: Option<[usize; 2]>,
    declined: Option<&'a str>,
    rows: usize,
    members: usize,
}

impl Fold {
    fn stopped(
        members: usize,
        sizes: Vec<usize>,
        refused: Option<[usize; 2]>,
        declined: Option<String>,
    ) -> Fold {
        Fold {
            members,
            sizes,
            refused,
            declined,
            bytes: Vec::new(),
            costs: Vec::new(),
            picks: Vec::new(),
        }
    }

    /// One JSON header line, then the native-endian `bytes`, `costs` and
    /// `picks` arrays. The reader runs on the same host, so native order is
    /// its order, and binary floats are exact by construction.
    pub fn write(&self, out: &mut impl Write) -> std::io::Result<()> {
        let header = Header {
            schema: RESULT,
            sizes: &self.sizes,
            refused: self.refused,
            declined: self.declined.as_deref(),
            rows: self.bytes.len(),
            members: self.members,
        };
        serde_json::to_writer(&mut *out, &header)?;
        out.write_all(b"\n")?;
        for value in &self.bytes {
            out.write_all(&value.to_ne_bytes())?;
        }
        for value in &self.costs {
            out.write_all(&value.to_ne_bytes())?;
        }
        for value in &self.picks {
            out.write_all(&value.to_ne_bytes())?;
        }
        Ok(())
    }
}

struct Pair {
    bytes: i64,
    cost: f64,
    parent: u32,
    pick: u32,
}

fn index(value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("index {value} does not fit in u32"))
}

/// Dense rank of each row's format string. Rust orders `str` by UTF-8 bytes,
/// which is the code-point order Python uses for `str`.
fn format_ranks(menu: &[(i64, f64, String)]) -> Result<Vec<u32>, String> {
    let mut order: Vec<usize> = (0..menu.len()).collect();
    order.sort_by(|&x, &y| menu[x].2.cmp(&menu[y].2));
    let mut ranks = vec![0u32; menu.len()];
    let mut rank = 0u32;
    for (position, &row) in order.iter().enumerate() {
        if position > 0 && menu[order[position - 1]].2 != menu[row].2 {
            rank += 1;
        }
        ranks[row] = rank;
    }
    index(menu.len()).map(|_| ranks)
}

fn by_bytes_then_cost(xb: i64, xc: f64, yb: i64, yc: f64) -> Ordering {
    // Every cost is finite here, so `partial_cmp` always answers.
    xb.cmp(&yb)
        .then(xc.partial_cmp(&yc).unwrap_or(Ordering::Equal))
}

/// Keep a row only when its cost is strictly below every cost kept before it.
fn pareto_retain<T>(rows: &mut Vec<T>, cost: impl Fn(&T) -> f64) {
    let mut best: Option<f64> = None;
    rows.retain(|row| {
        let keep = best.is_none_or(|b| cost(row) < b);
        if keep {
            best = Some(cost(row));
        }
        keep
    });
}

fn reduce_member(menu: &[(i64, f64, String)], ranks: &[u32], pareto: bool) -> Vec<u32> {
    let mut order: Vec<u32> = (0..menu.len() as u32).collect();
    order.sort_by(|&x, &y| {
        let (a, b) = (&menu[x as usize], &menu[y as usize]);
        by_bytes_then_cost(a.0, a.1, b.0, b.1).then_with(|| {
            if pareto {
                Ordering::Equal
            } else {
                ranks[x as usize].cmp(&ranks[y as usize])
            }
        })
    });
    if pareto {
        pareto_retain(&mut order, |&i| menu[i as usize].1);
    }
    order
}

fn check_menu(member: usize, menu: &[(i64, f64, String)]) -> Result<(), String> {
    match menu.iter().position(|row| !row.1.is_finite()) {
        Some(row) => Err(format!("member {member} row {row} has a non-finite cost")),
        None => Ok(()),
    }
}

/// Fold the members' menus into the group's frontier.
pub fn fold(request: &Request) -> Result<Fold, String> {
    if request.schema != REQUEST {
        return Err(format!(
            "request schema {:?} is not {REQUEST}",
            request.schema
        ));
    }
    let pareto = request.pareto;
    let (first, rest) = request
        .menus
        .split_first()
        .ok_or("a fold needs at least one member menu")?;
    check_menu(0, first)?;
    let first_ranks = format_ranks(first)?;
    let seed = reduce_member(first, &first_ranks, pareto);
    let mut bytes: Vec<i64> = seed.iter().map(|&i| first[i as usize].0).collect();
    let mut costs: Vec<f64> = seed.iter().map(|&i| first[i as usize].1).collect();
    let mut picks: Vec<u32> = seed.clone();
    let mut ranks: Vec<u32> = seed.iter().map(|&i| first_ranks[i as usize]).collect();
    let mut sizes = vec![bytes.len()];
    for (offset, menu) in rest.iter().enumerate() {
        let member = offset + 1;
        check_menu(member, menu)?;
        let member_ranks = format_ranks(menu)?;
        let rows = reduce_member(menu, &member_ranks, pareto);
        let pairs = bytes.len() as u128 * rows.len() as u128;
        if pairs > u128::from(request.max_pairs) {
            let refused = Some([bytes.len(), rows.len()]);
            return Ok(Fold::stopped(request.menus.len(), sizes, refused, None));
        }
        let capacity = usize::try_from(pairs).map_err(|_| "pair count overflows usize")?;
        let mut product = Vec::with_capacity(capacity);
        for parent in 0..bytes.len() {
            for &pick in &rows {
                let row = &menu[pick as usize];
                let cost = costs[parent] + row.1;
                let Some(total) = bytes[parent]
                    .checked_add(row.0)
                    .filter(|_| cost.is_finite())
                else {
                    let reason = format!(
                        "member {member}: a byte total leaves i64 or a cost total is not finite"
                    );
                    return Ok(Fold::stopped(
                        request.menus.len(),
                        sizes,
                        None,
                        Some(reason),
                    ));
                };
                product.push(Pair {
                    bytes: total,
                    cost,
                    parent: index(parent)?,
                    pick,
                });
            }
        }
        // `sort_by` is stable, as Python's `sorted` is.
        product.sort_by(|x, y| {
            by_bytes_then_cost(x.bytes, x.cost, y.bytes, y.cost).then_with(|| {
                if pareto {
                    Ordering::Equal
                } else {
                    ranks[x.parent as usize]
                        .cmp(&ranks[y.parent as usize])
                        .then(member_ranks[x.pick as usize].cmp(&member_ranks[y.pick as usize]))
                }
            })
        });
        if pareto {
            pareto_retain(&mut product, |p| p.cost);
        }
        let width = member;
        let mut next_picks = Vec::with_capacity(product.len() * (width + 1));
        for pair in &product {
            let start = pair.parent as usize * width;
            next_picks.extend_from_slice(&picks[start..start + width]);
            next_picks.push(pair.pick);
        }
        if !pareto {
            // Dense rank of each new format tuple: parent tuple, then this pick.
            let key = |p: &Pair| (ranks[p.parent as usize], member_ranks[p.pick as usize]);
            let mut order: Vec<usize> = (0..product.len()).collect();
            order.sort_by_key(|&i| key(&product[i]));
            let mut next_ranks = vec![0u32; product.len()];
            let mut rank = 0u32;
            for (position, &i) in order.iter().enumerate() {
                if position > 0 && key(&product[order[position - 1]]) != key(&product[i]) {
                    rank += 1;
                }
                next_ranks[i] = rank;
            }
            ranks = next_ranks;
        }
        bytes = product.iter().map(|p| p.bytes).collect();
        costs = product.iter().map(|p| p.cost).collect();
        picks = next_picks;
        sizes.push(bytes.len());
    }
    let width = request.menus.len();
    let columns = (0..width)
        .flat_map(|j| picks.iter().skip(j).step_by(width).copied())
        .collect();
    Ok(Fold {
        members: width,
        sizes,
        refused: None,
        declined: None,
        bytes,
        costs,
        picks: columns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu(rows: &[(i64, f64, &str)]) -> Vec<(i64, f64, String)> {
        rows.iter()
            .map(|&(b, c, f)| (b, c, f.to_string()))
            .collect()
    }

    fn rows(fold: &Fold) -> Vec<(i64, f64, Vec<u32>)> {
        let n = fold.bytes.len();
        (0..n)
            .map(|i| {
                let picks = (0..fold.members).map(|j| fold.picks[j * n + i]).collect();
                (fold.bytes[i], fold.costs[i], picks)
            })
            .collect()
    }

    fn request(pareto: bool, max_pairs: u64, menus: Vec<Vec<(i64, f64, String)>>) -> Request {
        Request {
            schema: REQUEST.to_string(),
            pareto,
            max_pairs,
            menus,
        }
    }

    #[test]
    fn pareto_keeps_first_of_ties_and_strict_improvements() {
        let a = menu(&[(2, 1.0, "b"), (1, 3.0, "a"), (2, 1.0, "c"), (3, 1.0, "d")]);
        let b = menu(&[(1, 0.5, "x"), (1, 0.5, "y")]);
        let out = fold(&request(true, 100, vec![a, b])).unwrap();
        assert_eq!(rows(&out), vec![(2, 3.5, vec![1, 0]), (3, 1.5, vec![0, 0])]);
        assert_eq!(out.sizes, vec![2, 2]);
        assert_eq!(out.refused, None);
    }

    #[test]
    fn sorted_mode_keeps_all_and_orders_ties_by_format_tuple() {
        let a = menu(&[(1, 1.0, "q"), (1, 1.0, "p")]);
        let b = menu(&[(1, 1.0, "z"), (1, 1.0, "y")]);
        let out = fold(&request(false, 100, vec![a, b])).unwrap();
        let picks: Vec<Vec<u32>> = rows(&out).into_iter().map(|r| r.2).collect();
        assert_eq!(picks, vec![vec![1, 1], vec![1, 0], vec![0, 1], vec![0, 0]]);
        assert_eq!(out.sizes, vec![2, 4]);
    }

    #[test]
    fn guard_refuses_before_building() {
        let a = menu(&[(1, 2.0, "a"), (2, 1.0, "b")]);
        let out = fold(&request(true, 3, vec![a.clone(), a])).unwrap();
        assert_eq!(out.refused, Some([2, 2]));
        assert_eq!(out.sizes, vec![2]);
        assert!(out.bytes.is_empty());
    }

    #[test]
    fn reply_is_a_header_line_then_native_columns() {
        let a = menu(&[(1, 2.0, "a"), (2, 1.0, "b")]);
        let out = fold(&request(true, 100, vec![a.clone(), a])).unwrap();
        let mut wire = Vec::new();
        out.write(&mut wire).unwrap();
        let split = wire.iter().position(|&b| b == b'\n').unwrap();
        let header: serde_json::Value = serde_json::from_slice(&wire[..split]).unwrap();
        assert_eq!(header["schema"], RESULT);
        assert_eq!(header["rows"], 3);
        assert_eq!(header["members"], 2);
        let body = &wire[split + 1..];
        assert_eq!(body.len(), 3 * (8 + 8 + 2 * 4));
        assert_eq!(&body[..8], &2i64.to_ne_bytes());
        assert_eq!(&body[48..52], &0u32.to_ne_bytes());
    }

    #[test]
    fn request_floats_parse_exactly() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut values = Vec::new();
        while values.len() < 200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = f64::from_bits(state);
            if value.is_finite() {
                values.push(value);
            }
        }
        let rows: Vec<String> = values.iter().map(|v| format!("[1,{v:?},\"a\"]")).collect();
        let text = format!(
            "{{\"schema\":\"{REQUEST}\",\"pareto\":true,\"max_pairs\":1,\"menus\":[[{}]]}}",
            rows.join(",")
        );
        let parsed: Request = serde_json::from_str(&text).unwrap();
        for (row, value) in parsed.menus[0].iter().zip(&values) {
            assert_eq!(row.1.to_bits(), value.to_bits());
        }
    }

    #[test]
    fn totals_outside_i64_or_finite_floats_decline() {
        for row in [
            (i64::MAX, 1.0, "a"),
            (i64::MIN, 1.0, "a"),
            (1, f64::MAX, "a"),
        ] {
            let out = fold(&request(true, 10, vec![menu(&[row]), menu(&[row])])).unwrap();
            assert!(out.declined.is_some());
            assert_eq!(
                (out.sizes, out.refused, out.bytes.len()),
                (vec![1], None, 0)
            );
        }
    }

    #[test]
    fn invalid_input_fails_closed() {
        assert!(fold(&request(true, 10, vec![menu(&[(1, f64::NAN, "a")])])).is_err());
        assert!(fold(&request(true, 10, vec![])).is_err());
        let mut wrong = request(true, 10, vec![menu(&[(1, 1.0, "a")])]);
        wrong.schema = "other".to_string();
        assert!(fold(&wrong).is_err());
    }
}
