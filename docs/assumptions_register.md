# Assumptions register

Each simulator parameter is classed as **Sourced** (value taken from or bounded by a cited source),
**Calibrated** (set so that the simulated system reproduces a stated target behaviour) or
**Assumed** (modelling judgement, no direct source). All Assumed and Calibrated values are varied in
`sensitivity.py`.

| ID | Parameter | Value | Class | Basis |
|---|---|---|---|---|
| A1 | Wafers per MOCVD run | 6 | Sourced (bounded) | Production planetary reactors for GaN-on-Si load 8 × 150 mm or 5 × 200 mm wafers per run (AIXTRON AIX G5+ C; Aixtron, 2018; Semiconductor Today, 2020). 6 lies within this range. |
| A2 | Growth time per run | 6–10 h | Sourced (bounded) | GaN HEMT structures typically need growth cycles of several hours (Charles et al., CEA, on high-growth-rate GaN on 200 mm Si). |
| A3 | Overhead per run (load, bake, cool) | 8 h | Assumed | Engineering judgement; varied indirectly through the run-time and capacity variants. |
| A4 | Reactors | 7 | Calibrated | Growth uses about 71% and maintenance about 9% of reactor time, so that 10-20% of orders are late in normal operation (A16). Varied 6-8. |
| A5 | Maintenance stops | mean every 12 days, 0.5-1.5 days | Sourced (bounded) | Production MOCVD uptime is reported above 90% (Veeco, Compound Semiconductor). These values give about 92% uptime. Varied (every 6 days; none). |
| A6 | Run yield | 90% | Assumed | No public epi-yield figures; varied 85-95%. |
| A7 | Orders per day | 2.3 | Calibrated | Gives about 71% reactor utilisation for growth plus about 9% maintenance downtime (see `capacity_report.py`), with a stable queue in every replication. Varied ±10%. |
| A8 | Wafers per order | 5-25 | Assumed | Small-batch specialty epi orders; affects runs per order only. |
| A9 | Post-growth processing and shipping | 25-35 days | Calibrated | Together with growth gives total lead times of about 5-9 weeks, consistent with an epi-wafer production lead time of 60 days quoted by a GaN-on-SiC epi supplier (HKTDC listing). Varied ±20%. |
| A10 | Base quoted lead time | 34 days + 0.5 × queue | Calibrated | Gives 10-20% late in normal operation. The promising rule is varied (fixed; stock-aware). |
| A11 | Late threshold | > 2 days | Assumed | Delivery-tolerance convention; stated in the report. |
| A12 | TMGa lead time, normal | 14-28 days | Assumed | No public precursor lead-time data. |
| A13 | Gallium shock: TMGa lead time | 30-50 days | Sourced (bounded) | After China's export licensing (1 Aug 2023), approval generally took over a month after contracts were signed (Cefai and Zhang, 2024, Fastmarkets); Chinese customs data showed no gallium exports in August 2023 (CNBC, 2023). Varied ±20%. |
| A14 | Gallium shock lag | 30 days | Sourced (bounded) | Stocks outside China were expected to cover two to three months (The Register, 2023, reporting analysts). 30 days is conservative; varied 15/45. |
| A15 | Gallium shock duration (R3) | 180 days | Sourced (bounded) | Exports fell for the rest of 2023 and recovered in 2024 as licences were granted (USGS, 2025). |
| A16 | Normal late share target | 10-20% | Assumed | Design target giving a meaningful but minority positive class. |
| A17 | Substrate lead time, normal / crunch | 21-42 / 60-90 days | Assumed (shorter than reported) | Market analysis reports typical substrate lead times of 8-12 weeks, extending to 16+ weeks in shortages (Mordor Intelligence, for sapphire). Simulated normal lead times are shorter and partly offset by the reorder point; crunch varied ±20%. Stated as a limitation. |
| A18 | Reorder points / order quantities | TMGa 250/300; substrate 2,200/2,500 | Calibrated | ROP ≈ usage over the maximum normal lead time plus safety stock; no stock-outs in normal operation. TMGa ROP varied ±20%. |
| A19 | R1 demand spike | +40% for 60 days | Assumed | Illustrative; affects R1 only. |
| A20 | Failed runs | Regrown until the required number of runs has passed (no retry limit) | Assumed | Simplification: no order is cancelled or split. About 26% of orders need at least one regrowth; the most seen in one order is 6 (see `capacity_report.py`). |
| A21 | Supplier lead-time randomness | One random number per supplier per calendar day | Design choice | Keeps factual and counterfactual runs aligned (Common Random Numbers); checked by verification test 10. |

## Context sources
- Export controls on gallium and germanium effective 1 Aug 2023 (MOFCOM/GAC; IEA policy database).
- Escalation: ban on gallium exports to the US announced 3 Dec 2024 (USGS, 2025; CSIS).
- Gallium spot price about +50% by mid-August 2023 and about +150% by May 2025 (Koh and Smowton, UKRI Compound Semiconductor Hub, in Compound Semiconductor).

## References (checked 16 December 2026)
- Cefai, S. and Zhang, N. (2024) *China's gallium export control continues to squeeze market, despite higher December exports*. Fastmarkets, 6 February. Available from: https://www.fastmarkets.com/insights/chinas-gallium-export-control-continues-to-squeeze-market-despite-higher-december-exports [Accessed 16 December 2026].
- CNBC (2023) *China exports zero germanium, gallium in August amid national security curbs*. 20 September. Available from: https://www.cnbc.com/2023/09/20/china-exports-zero-germanium-gallium-in-august-amid-national-security-curbs.html [Accessed 16 December 2026].
- Dair, L. (2025) Gallium. In: U.S. Geological Survey, *Mineral commodity summaries 2025*. Reston, VA: U.S. Geological Survey, pp. 74-75. Available from: https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-gallium.pdf [Accessed 16 December 2026].
- Zhang, J., Soliman, T.A. and Parry, J.L. (2023) China imposes new export controls on two minerals critical to the manufacture of semiconductors. *Mayer Brown Insights*, 27 July. Available from: https://www.mayerbrown.com/en/insights/publications/2023/07/china-imposes-new-export-controls-on-two-minerals-critical-to-the-manufacture-of-semiconductors [Accessed 16 December 2026].

Other sources named in the table (Aixtron, Semiconductor Today, Veeco, HKTDC listing, The Register, Mordor Intelligence, Charles et al., Koh and Smowton) are listed with full details in the report's reference list.
