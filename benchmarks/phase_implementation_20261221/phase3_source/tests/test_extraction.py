import unittest
from analysis.dashboard import extract, parse_reading
from analysis.pipeline import DashboardAnalyzer
from parsers.odometer import parse_odometer
class Tests(unittest.TestCase):
    def test_compact(self):
        self.assertEqual(parse_reading('ODO180637km')['value'],180637)
        self.assertEqual(parse_reading('TRIP A 413.2km')['field'],'trip_a')
    def test_noise(self):
        for t in ['H 1614','9838792835','+91 9838792835','98387928','40km/h','12:30','JN-0460-100']:
            self.assertIsNone(parse_reading(t))
    def test_phone_never_truncated_in_v1_or_v2(self):
        self.assertEqual(extract([dict(text='9838792835',confidence=.99,box=[[0,0],[100,0],[100,20],[0,20]])]),{})
        v1=parse_odometer([
            dict(text='9838792835',confidence=.99,box=[[0,850],[200,850],[200,870],[0,870]]),
            dict(text='1612',confidence=.62,box=[[0,200],[80,200],[80,220],[0,220]]),
        ], image_height=1000)
        self.assertEqual(v1['odometer']['value'], 1612)
    def test_no_decimal_inference(self):
        self.assertEqual(parse_reading('987126')['value'],987126)
    def test_short_labelled_and_leading_zeroes(self):
        box=[[0,0],[100,0],[100,20],[0,20]]
        for text, expected, digits in [('ODO 000000',0,'000000'),('ODO 7',7,'7'),('ODO 0.5',.5,'0.5')]:
            result=parse_odometer([dict(text=text,confidence=.99,box=box)])
            self.assertEqual(result['odometer']['value'],expected)
            self.assertEqual(result['odometer']['digits'],digits)
            self.assertEqual(result['unit']['source'],'defaulted')
    def test_crop_coordinates(self):
        self.assertEqual(DashboardAnalyzer.original_box([[0.5,0.5]],dict(resizeWidth=200,resizeHeight=100,orientation='original',crop=(10,20,100,50)),1000,800),[[10.,20.]])
    def test_unlabelled_not_accepted(self):
        self.assertEqual(extract([dict(text='180637',confidence=.99,box=[[0,0],[100,0],[100,20],[0,20]])]),{})
    def test_v1_parser_tripA_and_tripB(self):
        res=parse_odometer([
            dict(text='TRIP A 12.3',confidence=.95,box=[[0,0],[100,0],[100,20],[0,20]]),
            dict(text='TRIP B 45.6',confidence=.96,box=[[0,40],[100,40],[100,60],[0,60]]),
        ])
        self.assertEqual(res['tripA']['value'],12.3)
        self.assertEqual(res['tripB']['value'],45.6)
        self.assertEqual(res['trip']['value'],12.3)
    def test_v1_parser_unmerges_speedo_tick_40313422_and_prefers_above_kmh(self):
        res=parse_odometer([
            dict(text='20',confidence=.98,box=[[10,50],[30,50],[30,70],[10,70]]),
            dict(text='60',confidence=.98,box=[[10,90],[30,90],[30,110],[10,110]]),
            dict(text='80',confidence=.98,box=[[10,130],[30,130],[30,150],[10,150]]),
            dict(text='40313422',confidence=.97,box=[[100,150],[220,150],[220,180],[100,180]]),
            dict(text='km/h',confidence=.98,box=[[120,210],[180,210],[180,230],[120,230]]),
            dict(text='998877',confidence=.99,box=[[100,280],[220,280],[220,310],[100,310]]),
        ])
        self.assertEqual(res['odometer']['value'], 31342.2)
if __name__=='__main__': unittest.main()
