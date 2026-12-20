"""Write made-up CSV files with the same columns as the real ones, so the code can be built and tested
before the real data is allowed. Every value here is invented. Never report a result from it."""
from pathlib import Path
import numpy as np, pandas as pd

def main(folder="fake_data", seed=7):
    r = np.random.default_rng(seed); out = Path(folder); out.mkdir(exist_ok=True)
    prods = [("AAA", 500, 12.), ("BBB", 500, 11.), ("AAA", 150, 30.), ("CCC", 100, 40.), ("BBB", 33, 20.)]
    days = pd.date_range("2015-01-05", "2018-03-09"); season = 1 + .25 * np.sin((days.dayofyear - 110) / 365 * 2 * np.pi)
    live = {}
    for k in range(len(prods)):                      # deals switch on and off in blocks
        x, i = np.zeros(len(days), int), 0
        while i < len(days):
            off, on = r.integers(20, 60), r.integers(7, 25); x[i + off:i + off + on] = 1; i += off + on
        live[k] = x
    S, H, P, L, n = [], [], [], [], 0
    for c in range(14):
        ch, zone = ("INDIRECT", "ZONE1") if c < 9 else ("DIRECT", "ZONE2")
        habit = r.lognormal(2.1, .5, len(prods)); rate = r.uniform(.06, .22)
        for t, d in enumerate(days):
            if r.random() > rate * season[t] or d.weekday() == 6: continue
            n += 1; inv = f"F01-{n:05d}"; total = disc = 0
            for k in r.choice(len(prods), r.integers(1, 4), replace=False):
                b, f, price = prods[k]; q = max(1, int(r.lognormal(np.log(habit[k]), .45)))
                on = live[k][t] == 1
                if on and 6 <= q < 11: q = 11        # some customers climb to the bar
                rem = round(q * price * .0909, 2) if on and q >= 11 else 0.; net = round(q * price - rem, 2)
                code, pc = f"{10000 + k}.P1", f"FAKE_{b}{f}_9%"; coded = rem > 0 and r.random() > .4
                S.append(dict(TYPE_CANAL=ch, NUMERO_FACTURE=inv, ANNEE=d.year, MOIS=d.month, JOUR=d.day, CodeClient=f"FAKE{c:03d}",
                    CODE_PRODUIT=code, PRODUIT=f"{b} {f} CL", BRAND=b, ACTIVITE="EAU", CONDITIONNEMENT="PET", FORMAT=f, PARFUM="NORMAL   ",
                    QTE_PACK=q, QTE_GRATUIT=0, REMISE=rem, CA_NET=net, PROMO_CODE_ARTICLE=pc if coded else "NULL",
                    b_PROMOTYPE="% DISCOUNT" if coded else "NULL", PROMO_CODE_MIX_ARTICLE="NULL", c_PROMOTYPE="NULL"))
                L.append(dict(SINVOICE_CODE=inv, SINVOICE_LINE_NUMBER=10, PRODUCT_CODE=code, QUANTITY=q, UNITPRICE=price, DISCOUNT=rem, FREEGOODLINE=0, SOLDOUT=0))
                if rem: P.append(dict(SINVOICE_CODE=inv, PROMO_CODE=pc, PAIEDPRODUCT_CODE=code, PROMOTYPE=1, MINIMUMVALUE=11., BREAKPOINTQUANTITY=float(q), DISCOUNT=rem))
                total += net; disc += rem
            H.append(dict(SINVOICE_CODE=inv, PRICELIST_CODE=zone, AMOUNT=total, DISCOUNT=disc, THEDATE=d, **{"Code client": f"FAKE{c:03d}"}))
    C = [dict(date=f"{y}-{m:02d}-01", event=e, notes="made up") for y, a in zip(range(2015, 2019), (4, 4, 3, 2)) for m, e in ((a, "Ramadan start"), (a + 1, "Ramadan end"))]
    for nme, rows in dict(sales_rows=S, invoice_head=H, invoice_lines=L, promo_details=P, calendar_events=C).items():
        pd.DataFrame(rows).to_csv(out / f"{nme}.csv", index=False)
    print(f"made-up data written to {out}/ ({len(S):,} lines, {n:,} invoices)")

if __name__ == "__main__":
    main()
