# Reading an A/B test, start to finish

A retailer emailed two thirds of 64,000 past customers and held back the rest.
This repo reads that experiment the way I would read a live one: decide what
counts before looking, check the split was fair, estimate the effect with its
uncertainty, split it by customer segment, and make a call.

**Data:** [Kevin Hillstrom's MineThatData email challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).
Customers who bought in the past year were randomly given a Mens email, a Womens
email or no email. Visits, purchases and spend were tracked for two weeks.

## The call

**Send the Mens email to the whole list.** It more than doubled the purchase
rate, it worked in every segment I tested, and the Womens email did not beat it
in any of them, including customers who had only ever bought womenswear.

| Two weeks after the send | No email | Mens email | Womens email |
|---|--:|--:|--:|
| Customers | 21,306 | 21,307 | 21,387 |
| **Bought (primary)** | 0.57% | **1.25%** | 0.88% |
| Lift vs no email | | **+0.68 pp** [+0.48, +0.89] | +0.31 pp [+0.13, +0.50] |
| Visited the site | 10.62% | 18.28% | 15.14% |
| Lift vs no email | | +7.66 pp [+6.90, +8.42] | +4.52 pp [+3.80, +5.25] |
| Spend per customer | $0.65 | $1.42 | $1.08 |
| Lift vs no email | | +$0.77 [+$0.45, +$1.11] | +$0.42 [+$0.13, +$0.71] |

Brackets are 97.5% confidence intervals (two comparisons, so each gets half of
the usual 5%). Per 10,000 emails, the Mens email brought in 68 extra orders
[48, 89] and the Womens email 31 [13, 50].

![Lift versus no email](results/effects.png)

## How I got there

**1. Decide what counts first.** Primary metric: bought within two weeks. Secondary:
visited, and spend per customer. Two comparisons, each email against no email,
with Holm-adjusted p-values. With about 21,300 customers per group, the test can
detect a 0.25 pp change in purchase rate at 80% power. That is 43% of the 0.57%
baseline, so this experiment can only see large effects on purchases. Both
emails cleared it.

**2. Check the split was fair.** The three groups are the size a three-way coin
flip would give (chi-square p = 0.90). Across every customer trait measured before
the send (11 columns once categories are split out), the largest gap between
groups is 0.014 standard deviations. Nothing
here suggests broken randomisation.

**3. Estimate the effect.** Purchase and visit rates use a Newcombe interval and a
two-proportion z-test. Spend is zero for 99% of customers and heavy-tailed for
the rest, so its interval is a bootstrap (5,000 resamples).

**4. Ask where the spend comes from.** Buyers spent about the same with or without
an email: $114 with none, $114 with the Mens email and $122 with the Womens
email. That last figure rests on only 189 buyers with very uneven spend, so I
read nothing into the $8 gap. The spend lift looks like more buyers, not bigger
baskets. This compares people who chose to buy, so it
describes the lift and is not a causal estimate.

**5. Split by segment.** Two cuts, fixed in the code before any segment result was
computed: what the customer bought before, and whether they are new.

![Purchase lift by segment](results/segments.png)

- The Mens email lifts purchases by about the same amount for menswear-only
  buyers (+0.60 pp) and womenswear-only buyers (+0.57 pp), and for new and
  existing customers. None of its segment differences is distinguishable from zero.
- The Womens email works for womenswear-only buyers (+0.51 pp) and does nothing
  measurable for menswear-only buyers (+0.06 pp). That gap holds up after
  correction (Holm p = 0.03), and it is much clearer on visits: +7.4 pp against +1.1 pp.
- The Womens email also does more for new customers (+0.53 pp) than existing
  ones (+0.09 pp, Holm p = 0.03). New and existing customers have a similar mix
  of past purchases, so this is not the same finding twice.
- Customers who bought both ranges are too few to read: the no-email group has
  20 purchases. The chart shows them with hollow markers.

Compared directly, the Mens email beats the Womens email by 0.37 pp on
purchases (95% interval +0.17 to +0.57). I treat that as exploratory: it was not
one of the two planned comparisons.

**Why not send each email to its own audience?** Because the Womens email never
comes out ahead. Among womenswear-only buyers, the group it is aimed at, it lifts purchases
by +0.51 pp and the Mens email lifts them by +0.57 pp. Among new customers the
Mens email is also ahead (+0.74 pp against +0.53 pp), and among menswear-only
buyers it is far ahead (+0.60 pp against +0.06 pp). A targeted send could at best
match sending the Mens email to everyone, with two campaigns to run instead of
one. The womenswear-only gap is too small to call either way, so the next test I
would run is the two emails head to head on those buyers.

## What I would not claim

- **Profit.** The figures are revenue per email sent. The data has no send cost,
  no margin and no unsubscribes, so the lift could still lose money or cost
  future reach.
- **Why the Mens email wins.** The two emails differ in both design and
  merchandise. The data cannot say which of the two did the work, or why an
  email about menswear moves womenswear-only buyers. That is not explained.
- **Anything past two weeks.** Some of these purchases may have been pulled
  forward from later weeks.
- **That this was pre-registered.** This is a retrospective read of a well-known
  public dataset. The metrics, segments and correction rules sit in constants at
  the top of the code and were fixed before effects were computed, but the
  baseline for the power calculation comes from the control group itself, and
  nobody can un-know a famous dataset. In a live test all of it would be written
  down before launch.
- **Tight spend intervals.** With only 578 buyers, a percentile bootstrap can
  run slightly narrow. A two-part model (buy or not, then how much) is the
  natural cross-check and is not in here.
- **Clean rows.** The file has no customer id. 6,562 rows are exact copies of
  another row. None of them has a purchase and 6,530 sit at the $29.99 minimum
  of past-year spend, where 12% of customers are bunched, so they look like
  ordinary ties, not repeated customers. I kept them all.

Corrections cover the two emails within each metric, and the four segment
contrasts within each metric. They do not cover the three metrics together,
which is why purchase is the one metric the call rests on.

## What I would add in a live test

- Unsubscribes and complaints as a guardrail, agreed before launch.
- A longer window, to see whether the lift is new demand or borrowed.
- A design that varies the email's look and its merchandise separately.

## Run it

```bash
pip install -r requirements.txt
python src/analysis.py     # prints the read, writes results/
```

On first run the script fetches the 4 MB CSV into data/ itself. Fixed seed,
about five seconds on a laptop. The figures above come from the
printed run and `results/metrics.json`.

## Layout

```
src/analysis.py    # the whole read: checks, effects, segments, charts
results/           # metrics.json and the two charts
```
