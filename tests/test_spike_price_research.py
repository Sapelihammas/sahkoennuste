"""Synthetic tests only; no restricted notices or future data."""
import unittest
import numpy as np
import pandas as pd
from spike_price_research import correction,price_metrics,qualifies,select_rule,matched
from forecast_extended import VAT

class SpikePriceTests(unittest.TestCase):
    def test_risk_gating_and_upward_cap(self):
        x=correction([5,6,40,1],[.05,.5,.5,1.],[50,30,20,100],[50,30,20,100],{'method':'tail','cutoff':.2,'strength':1})
        np.testing.assert_allclose(x,[5,18,40,26])
    def test_weighted_rule_and_invalid_risk(self):
        x=correction([5,6],[.4,.15],[30,40],[9,12],{'method':'weighted','cutoff':.2,'strength':.5})
        np.testing.assert_allclose(x,[7,6])
        with self.assertRaises(ValueError):correction([5],[1.2],[30],[9],{'method':'tail','cutoff':.2,'strength':1})
    def test_error_decomposition_and_gate(self):
        d=pd.DataFrame({'actual':np.array([5,30,50])/VAT,'base':[3,10,20],'target':pd.date_range('2026-01-01',periods=3,freq='h',tz='UTC')})
        b=price_metrics(d,d.base);c=price_metrics(d,[3,15,23]);bad=price_metrics(d,[20,15,23]);
        self.assertAlmostEqual(b['mae'],52/3);self.assertAlmostEqual(b['spike_contribution'],50/3)
        self.assertTrue(qualifies(b,c));self.assertFalse(qualifies(b,bad))
    def test_rule_selected_only_from_validation_and_can_fail(self):
        d=pd.DataFrame({'actual':np.array([5,30,40])/VAT,'base':[5,20,20],'risk20':[.1,.1,.1],'tail':[50,50,50],'weighted':[30,30,30],'target':pd.date_range('2026-01-01',periods=3,freq='h',tz='UTC')})
        rule,passed,m,allv=select_rule(d)
        self.assertFalse(passed);self.assertEqual(len(allv),18)
    def test_exact_origin_target_match(self):
        b=pd.DataFrame({'origin':[1,1],'target':[2,3],'base':[4,5]})
        x=pd.DataFrame({'origin':[1],'target':[2],'risk20':[.2]})
        with self.assertRaises(ValueError):matched(b,x)

if __name__=='__main__':unittest.main()
