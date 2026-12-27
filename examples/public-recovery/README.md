# Public procurement controls

These are hypothetical recovery exercises built from selected public fields.
The two countries have separate rules. A simulated pass proves only the stated
checks on these inputs. No agency is being evaluated, and nothing here issues
a contract, approves a change, or supplies legal advice.

From an installed source checkout run the following offline.

```sh
python scripts/demo_public_recovery.py public-demo
sqlite3 public-demo/recovery.sqlite < examples/public-recovery/queries.sql
python scripts/compare_recovery_coverage.py --public
```

The last command compares the original traversal with explicit necessary
work where available. It verifies decisions, efficient plans and all
minimum-count ties, including workload, timestamps and affected IDs.
The [coverage example](../../docs/recovery-planning.md#declaring-necessary-work)
explains how to apply that constraint and when to leave it out.

The input file `facts.json` contains dates, amounts, identifiers, classifications
and fingerprints. All 24 examples work without opening the primary texts.
To extract the numbered passages again, opt into HTTPS retrieval first.

```sh
python scripts/public_recovery_sources.py --fetch new-snapshot
python scripts/demo_public_recovery.py --sources new-snapshot public-with-text
```

The loader checks the original bytes for legislation, the workbook and the
calendar. The UK procurement API generates fresh envelope timestamps. For
these feeds the check covers the projected fields, including release IDs and
date arrays, plus the licence and pagination guard. Original and retrieved
file digests are kept separately. A changed source fails the check. Use a
preserved snapshot for historical comparisons. Raw procurement responses
are excluded from the export. Access `--from-dir` with the ten original files
named in [sources.json](sources.json) to rebuild from a private local copy.

For the separate recursive-delegation regression, first run
`python scripts/demo_route_restoration.py --out baseline --with-reissue` with
the evaluation and ontology extras. Add `--routes baseline` to the public
demo to check eight historical proofs against both ledgers. The assumed
workload is 20 minutes for X and 10 per prerequisite. X reaches two extra
targets via the declared file and archive dependencies. No new ledger
events are appended by the comparison.

## Japan

The [Digital Agency's June 2026 negotiated-contract workbook](https://www.digital.go.jp/assets/contents/node/basic_page/field_ref_resources/45abf2fe-682c-4869-a253-696f73a2f29b/3215bf93/20260803_procurement_proper_public_procurement_list_02.xlsx)
records a 1 June agreement after a repeated competition without a winner.
Sheet 1, cells D6/G6/H6/I6 supply the date, basis, JPY 20,000,000 planned
price and JPY 19,800,000 contract amount. This is a retrospective exercise.
No winning bid is recorded here. The alternative where a winner declines
reuses the contract amount as an invented winning cap.

The pinned [予算決算及び会計令](https://laws.e-gov.go.jp/law/322IO0000000165?occasion_date=20260601)
revision starts on 30 April 2026. The adapter selects numbered text. The
following deliberately limited checks are hand-authored in
[public_recovery_cases.py](../../scripts/public_recovery_cases.py).

* Article 99-2 covers no bidders or a repeat without a winner. Hold a
  first unsuccessful round for review. Preserve the planned price and
  previous conditions except the contract bond and performance deadline.
* Under 99-3, the refusal case retains the bond condition, allows the
  performance deadline exception and checks the winning amount ceiling.
* For 99-4 check both apportionability and the total in this illustration.
  Splitting a contract and dividing review work between people are separate.
* Keep the qualified estimate request in 99-6 visible for human review.
  The consultation exception in 102-4(1)(7) is read with its parent proviso.
  Neither supplies approval authority.

## United Kingdom

Use [Procurement Act 2023 section 51](https://www.legislation.gov.uk/ukpga/2023/54/section/51)
with [section 123](https://www.legislation.gov.uk/ukpga/2023/54/section/123),
[Cabinet Office guidance, paragraphs 44–47](https://www.gov.uk/government/publications/procurement-act-2023-guidance-documents-procure-phase/guidance-contract-award-notices-and-standstill-html)
and [bank holidays](https://www.gov.uk/bank-holidays). The notice controls
use 18 December 2025 versions. The winter simulation uses sections retrieved
in December 2026. Keep 51(3)(d) and (f) with their parent exception.
The eight-day illustration counts an eligible publication day and skips
weekends and holidays in any UK division. It models a working-day desk
opening at 09:00 London time in winter. An exempt framework with a voluntary
period still observes that period. A short voluntary period needs review.
No suspensions, challenges, other exceptions or summer hours are modelled.
Earliest signature dates are separate operational limits. They do not
replace a stated standstill end or establish the actual signing date.

[Find a Tender update 084418-2025](https://www.find-tender.service.gov.uk/Notice/084418-2025/PDF)
and the [release history](https://www.find-tender.service.gov.uk/api/1.0/ocdsReleasePackages/ocds-h6vhtk-058c6d)
assign the same amendment text to awards 1–3. The specific statement names
lot 3. Correct its index only. Missing information on the period and the
ambiguous midnight wording leave the signing question open. The narrow
matcher requires that reviewed sentence and a matching lot. It cannot
interpret arbitrary amendments. Later signing timestamps retain the
published offset and live only in the retrospective report and input data.

Two exploratory one-page samples use the [Find a Tender API](https://www.find-tender.service.gov.uk/apidocumentation/1.0/GET-ocdsReleasePackages).
The day filter included only legacy legal bases. A second, unfiltered hour
covers the update. The samples may overlap and must be reported separately.

| Window on 18 Dec 2025 UTC | Releases | Awards | Missing signature date | Before / same / after the ninth working day |
|---|---:|---:|---:|---:|
| Whole day with `stages=award` | 77 | 96 | 96 | 0 / 0 / 0 |
| 14:00–14:59:59, all stages | 75 | 64 | 51 | 3 / 4 / 6 |

Of 75 releases, 18 have no awards. Five of 64 award rows have a standstill
end, all on 31 December. Four above-threshold open rows without a flagged
special regime or update have a projected signature date, one on 5 January
and three later. The three early dates belong to other groups. The two
comparisons use a common illustrative baseline, even for exemption and
amendment controls. A date difference alone establishes no breach.

## Attribution and scope of reuse

Retrieved on 26 December 2026 UTC. The project selected fields, normalized
dates, extracted clauses and added its own assumptions and interpretations.
There is no governmental endorsement. No supplier contact data, third-party
graphics, logos or entire procurement workbooks are included.

* 出典　デジタル庁「[公共調達の適正化に係る情報の公表](https://www.digital.go.jp/procurement/proper-public-procurement)」、
  e-Gov法令検索「[予算決算及び会計令](https://laws.e-gov.go.jp/law/322IO0000000165)」を加工して作成。
  [デジタル庁の方針](https://www.digital.go.jp/copyright-policy)、
  [e-Govの利用規約](https://laws.e-gov.go.jp/terms)、
  [公共データ利用規約 第1.0版](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0)。
* UK legislation © Crown copyright. Find a Tender releases carry the
  OGL in the package licence field. Contains public sector information
  licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
* See [the exact ten URLs and original digests](sources.json). The project
  licence applies to the code. Source data retain their respective terms.
