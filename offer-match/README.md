# Offer break-even calculator

I built this to answer a question I kept coming back to. If two jobs offer the same salary in different cities, how much cheaper would one apartment have to be for me to come out even?

## How I use it

1. Pick where I'd live for each offer. Check the work location under each city. The starting example compares two $115,000 offers with illustrative expenses.
2. Enter annual base salary and monthly rent, commuting and other costs in US dollars. I put anything else I want to budget for in other costs. Empty expense fields count as zero.
3. Choose **2026 estimate** or enter average **Monthly net** from base pay. For other locations I use my own net figure. I leave paycheck deductions out of costs if the net already includes them.
4. To compare total compensation, expand **Bonus & equity**, enter annual values and check the box. I count only shares vesting this year, valued as if sold at vest. I leave this off to see whether the base covers my expenses.
5. Under **Break even**, select the offer I want to change. The two numbers are alternatives. One holds rent fixed and finds the lowest whole-dollar base that matches or beats the other offer. The other holds pay fixed and rounds the affordable monthly rent down to the nearest dollar.

Cash left is take-home pay minus expenses entered. A negative result means a shortfall. A zero salary threshold means the other offer's balance is low enough to match without base pay. If I use monthly net, the solver projects salary and extra pay at my entered net-to-gross ratio. Changing the base input requires updating the net figure too.

## Run locally

I run `python3 -m http.server 8000` from the directory containing `offer-match/` and open [the calculator](http://localhost:8000/offer-match/). On Windows I can use `py -m http.server 8000`. Opening `index.html` directly also works, though browser storage may differ.

The page runs entirely in the browser. **Remember offers** saves the last valid pair in localStorage on this origin. Clearing the checkbox or using **Reset example** clears that saved comparison. Anyone with access to the same browser profile can see it.

## Assumptions and limits

I modeled 2026 for one full-year, single W-2 employee under 65 who cannot be claimed as a dependent, with no dependents, no other income and standard deductions. Included pay is capped at $500,000 per offer. I average all pay and modeled taxes across 12 months. Actual pay periods, withholding, insurance, retirement contributions, itemizing and additional credits can change the result.

- San Francisco assumes California employment, SDI and the single personal exemption credit with an estimated phaseout.
- New York City includes state recapture, employee paid family leave and city tax reduced by school credits, floored at zero.
- Jersey City assumes all work in NYC and all wages taxable in both states. I subtract the smaller of NY and NJ state liabilities from NJ tax. This excludes split-state work, partial years, renter deductions and local NJ employment.
- I use continuous marginal brackets instead of rounded tax lookup tables. The salary search checks intervals separately where tax rules can cause a drop in take-home pay. The amounts are planning estimates.

## 2026 calculation references

- [IRS rates and deductions](https://www.irs.gov/newsroom/working-families-tax-cuts-individuals-and-workers) and [Social Security and Medicare](https://www.irs.gov/taxtopics/tc751)
- [California Schedule X](https://www.ftb.ca.gov/forms/2026/2026-540-tax-rate-schedules.pdf), [indexed amounts](https://www.ftb.ca.gov/about-ftb/newsroom/tax-news/2026/10.html), [phaseout reference](https://spidell.com/spidellweb/public/editorial/cat/1026-tax-rates-2026.pdf) and [SDI](https://edd.ca.gov/siteassets/files/pdf_pub_ctr/de202.pdf)
- [NY IT-2105-I, worksheets 7–8 and city schedules](https://www.tax.ny.gov/pdf/2026/inc/it2105i_2026.pdf) and [paid family leave](https://paidfamilyleave.ny.gov/2026)
- [NJ-1040 instructions and rate schedules](https://www.nj.gov/treasury/taxation/pdf/current/1040i.pdf) and [credit for tax paid elsewhere](https://www.nj.gov/treasury/taxation/njit14.shtml)
