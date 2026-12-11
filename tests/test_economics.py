"""Regression: monetary totals must use the same exact-duplicate policy as baskets."""
from pathlib import Path
import csv
import importlib.util
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('business_economics',ROOT/'research/business/economics.py')
economics=importlib.util.module_from_spec(spec); spec.loader.exec_module(economics)


class EconomicsTests(unittest.TestCase):
    def test_exact_duplicate_does_not_inflate_receipt_or_revenue(self):
        a=['receipt','sku_a','A','Flowers','Flowers',2,25,50,0,0,'2026-05-01T10:00:00','Приход','store']
        b=['receipt','sku_b','B','Flowers','Flowers',1,30,30,0,0,'2026-05-01T10:00:00','Приход','store']
        ret=['return','sku_b','B','Flowers','Flowers',1,30,30,0,0,'2026-05-01T11:00:00','Возврат','store']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.csv'
            with path.open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f);writer.writerow([f'column{i}' for i in range(13)]);writer.writerows([a,a,b,ret])
            baskets,months,prices,meta,total,revenue,returns=economics.load(path)
        self.assertEqual(baskets['receipt'],{'sku_a','sku_b'})
        self.assertEqual(total['receipt'],80)
        self.assertEqual(revenue[5],80)
        self.assertEqual(returns,30)
        self.assertEqual(len(baskets),1)

    def test_zero_conversion_keeps_costs_and_zero_revenue(self):
        revenue,net=economics.scenario({'checks_month':600},.7,0,150,.5,490)
        self.assertEqual(revenue,0)
        self.assertAlmostEqual(net,-490-600*.7*3/3600*350)


if __name__=='__main__':
    unittest.main()
