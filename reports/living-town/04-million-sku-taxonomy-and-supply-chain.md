# Report 35 — Million-SKU UN ISIC/HS Item Taxonomy & Hybrid Domestic / Import-Export Supply Chain (`v26`)

> **Status:** Implemented & verified in `worldgen::sku_catalog` and `sandbox_world::supply_network`.
> **Objective:** Scale item diversity from dozens of hardcoded enums to **tens of millions of unique, deterministic, addressable SKUs (`ItemSkuId(u64)`)** backed by real-world **UN ISIC Rev. 4** & **WCO Harmonized System (HS)** classifications, while solving the classic supply-chain simulation tractability problem via **Rational Import-Export Trade Ports**.

---

## 1. Real-World Economic & Industrial Taxonomy Study

Real economies organize every tradable good along two complementary international standards:
1. **UN ISIC Rev. 4 (International Standard Industrial Classification):** 21 top-level economic activity sections (`A` Agriculture/Forestry/Fishing, `B` Mining, `C` Manufacturing, `D` Electricity/Gas, `E` Water/Waste, `F` Construction, `G` Wholesale/Retail, `H` Transport/Storage, `I` Accommodation/Food Services, `J` Information, `K` Finance, `M` Professional/Technical, `Q` Health, `R` Arts/Recreation).
2. **WCO Harmonized System (HS 6-Digit Commodity Nomenclature):** ~5,300 standardized 6-digit trade headings (`0201` chilled prime beef, `0808` orchard apples, `0901` green/roasted coffee, `2204` wine, `2208` distilled spirits, `8542` electronic integrated circuits, `8703` passenger vehicles, `9403` wooden furniture).

### Why Hardcoding 1,000,000 Structs Fails — And How Bit-Packed Parametric SKUs Succeed
Storing millions of bespoke item rows in JSON/RON explodes load times and memory. Instead, `worldgen::sku_catalog::ItemSkuId(u64)` uses a **48-bit deterministic combinatorial address** across 6 orthogonal economic dimensions:

| Bit Field | Dimension | Cardinality | Real-World Meaning |
|---|---|---:|---|
| `bits 0..6` | `hs_family` (`0..64`) | 64 | Canonical WCO HS commodity chapter + UN ISIC section + base BoM recipe |
| `bits 6..11` | `varietal_or_material` (`0..32`) | 32 | Cultivar, alloy, wood species, weave, cattle breed, roast profile |
| `bits 11..16` | `origin_terroir` (`0..32`) | 32 | Domestic county/watershed vs global export terroir (Islay, Piedmont, Ethiopia, Hokkaido, Sicily, Napa, Illinois Corn Belt, Alpine Cordillera) |
| `bits 16..19` | `craft_tier` (`0..8`) | 8 | Industrial Commodity → Artisan → Reserve → Grand Cru / Bespoke |
| `bits 19..23` | `pack_format` (`0..16`) | 16 | Loose bulk, 250g tin, 750ml bottle, 6-pack crate, restaurant wholesale case, cold-chain pallet |
| `bits 23..26` | `vintage_or_spec` (`0..8`) | 8 | Harvest year, aging bracket (e.g., 45-day dry-aged, 16-year cask), model generation |

$$\text{Total Unique Addressable SKUs} = 64 \times 32 \times 32 \times 8 \times 16 \times 8 = \mathbf{67,108,864\text{ unique items}}$$

Every `ItemSkuId` decodes in **O(1) zero-allocation time** via `decode_sku(id)` into exact human-readable title, HS 6-digit code, ISIC section, mass, shelf-life, cold-chain requirement, base wholesale price, import tariff (`bps`), and domestic vs imported sourcing eligibility.

---

## 2. The "Smart Import-Export Valve" for Supply Chain Rationality

Simulating every single mine, petroleum refinery, lithium smelter, and 3nm lithography fab inside one Illinois-sized region is both unrealistic and computationally pointless. Real regional economies are **open trade systems**:
- **Tier 1 — Domestic Regional Production (Simulated End-to-End):** Local orchards, cattle/venison ranches, dairies, grain mills, bakeries, timber sawmills, brick kilns, furniture workshops, craft breweries, and restaurants/hotels (`sandbox_world::gastronomy` + `supply_network`) transform local primary resources into intermediate and finished SKUs via explicit **Bill-of-Materials (`BomRecipe`)** edges.
- **Tier 2 — External World Trade Ports (Smart Import/Export Abstraction):** Three realistic gateway archetypes (`MaritimeContainerPort`, `ContinentalRailFreightHub`, `AirCargoPerishablesHub`) connect the region to the wider world:
  - **Imports** non-local or high-complexity upstream inputs (semiconductor chips, single-origin green coffee, Valrhona cacao, Sicilian blood oranges, Islay single-malt, Champagne, Japanese yuzu, specialty pharmaceuticals) subject to **real transit lead-times (`1..21` days), customs tariffs (`0..25%`), freight surcharge, cold-chain decay, and external supply shocks**.
  - **Exports** regional comparative-advantage surpluses (midwest grain, dry-aged prime beef, alpine timber, heritage furniture, machinery) to earn foreign exchange and balance the regional trade ledger (`regional_trade_balance_usd`), preventing "magic infinite money" exploits!
- **Tier 3 — Dynamic Market Clearing & Cross-Price Substitution:** When an import shock (e.g., port strike or tariff hike) spikes imported citrus/coffee/spirit prices, wholesale buyers and ordinary households rationally shift demand toward domestic substitutes (e.g., local Honeycrisp cider, regional rye whiskey, domestic heirloom tomatoes) based on explicit cross-price elasticity — preserving logical economic dynamics without stalling the simulation.
