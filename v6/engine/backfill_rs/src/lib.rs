use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 单日记录
#[derive(Clone, Serialize, Deserialize)]
#[pyclass]
pub struct DayRecord {
    pub date: String,
    pub nav: f64,
    pub cash: f64,
    pub positions: HashMap<String, f64>, // idx -> shares
}

#[pymethods]
impl DayRecord {
    #[getter]
    fn date(&self) -> String { self.date.clone() }
    #[getter]
    fn nav(&self) -> f64 { self.nav }
}

/// 单组参数回填
fn simulate_single(
    weight_maps: &HashMap<String, HashMap<String, f64>>, // date -> {idx: weight}
    prices_by_idx: &HashMap<String, HashMap<String, f64>>, // idx -> {date: price}
    dates: &[String],
    vol_target: f64,
    max_per: f64,
    max_dd: f64,
    dd_floor: f64,
    init_cash: f64,
    commission: f64,
) -> Vec<DayRecord> {
    let mut cash = init_cash;
    let mut positions: HashMap<String, f64> = HashMap::new(); // idx -> shares
    let mut nav_history: Vec<f64> = vec![1.0];
    let mut records = Vec::with_capacity(dates.len());

    for (di, date) in dates.iter().enumerate() {
        // 当日权重（如果缺失则等权）
        let day_weights = match weight_maps.get(date) {
            Some(w) => w.clone(),
            None => continue,
        };

        // 计算总资产
        let mut total_value = cash;
        for (idx, shares) in &positions {
            if let Some(price_map) = prices_by_idx.get(idx) {
                if let Some(&price) = price_map.get(date) {
                    total_value += shares * price;
                }
            }
        }
        let nav = total_value / init_cash;
        nav_history.push(nav);

        // 风控：DD 止损 + 波动率缩放
        let peak = nav_history.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let dd = nav / peak - 1.0;
        let mut cash_factor: f64 = 1.0;
        if dd < -max_dd {
            cash_factor = cash_factor.min(dd_floor);
        }
        if nav_history.len() >= 20 {
            let recent: Vec<f64> = nav_history[nav_history.len()-20..]
                .windows(2).map(|w| w[1]/w[0] - 1.0).collect();
            let mean_ret = recent.iter().sum::<f64>() / recent.len() as f64;
            let var = recent.iter().map(|r| (r - mean_ret).powi(2)).sum::<f64>() / recent.len() as f64;
            let ann_vol = var.sqrt() * (252.0_f64).sqrt();
            if ann_vol > vol_target {
                cash_factor = cash_factor.min(vol_target / ann_vol);
            }
        }

        // 执行调仓
        let mut new_positions: HashMap<String, f64> = HashMap::new();
        let mut buy_cost = 0.0;
        let mut sell_proceeds = 0.0;

        for (idx, &target_w) in &day_weights {
            let adj_w = target_w * cash_factor;
            if adj_w <= 0.0 { continue; }
            if let Some(price_map) = prices_by_idx.get(idx) {
                if let Some(&price) = price_map.get(date) {
                    let target_value = total_value * adj_w;
                    let target_shares = (target_value / price).max(1.0).floor();
                    new_positions.insert(idx.clone(), target_shares);

                    let old_shares = positions.get(idx).copied().unwrap_or(0.0);
                    let delta = (target_shares - old_shares).abs();
                    let trade_cost = delta * price * commission;
                    if target_shares > old_shares {
                        buy_cost += target_shares * price + trade_cost;
                    } else {
                        sell_proceeds += old_shares * price - trade_cost;
                    }
                }
            }
        }

        cash = cash + sell_proceeds - buy_cost;
        positions = new_positions;

        records.push(DayRecord {
            date: date.clone(),
            nav,
            cash,
            positions: positions.clone(),
        });
    }
    records
}

/// Python 入口：跑多组参数
#[pyfunction]
fn run_backfill(
    weight_maps_py: HashMap<String, HashMap<String, f64>>,
    prices_py: HashMap<String, HashMap<String, f64>>,
    dates_py: Vec<String>,
    param_sets: Vec<(f64, f64, f64, f64)>, // (vol_target, max_per, max_dd, dd_floor)
    init_cash: f64,
    commission: f64,
) -> PyResult<Vec<Vec<DayRecord>>> {
    let dates = dates_py;
    let weight_maps = weight_maps_py;
    let prices_by_idx = prices_py;

    // rayon 并行跑多组参数
    let results: Vec<Vec<DayRecord>> = param_sets
        .par_iter()
        .map(|&(vol, mp, md, df)| {
            simulate_single(&weight_maps, &prices_by_idx, &dates, vol, mp, md, df, init_cash, commission)
        })
        .collect();

    Ok(results)
}

/// Python 模块注册
#[pymodule]
fn backfill_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_backfill, m)?)?;
    m.add_class::<DayRecord>()?;
    Ok(())
}
