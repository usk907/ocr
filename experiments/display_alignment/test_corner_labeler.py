"""Geometry and persistence checks; synthetic points are never dataset labels."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from corner_labeler import points, transform, validate, write_json


class GeometryChecks(unittest.TestCase):
    def test_continuous_rotation_and_exif_roundtrip(self):
        for exif in range(1,9):
            for angle in (0,17.25,57.3,90,137.8,180,221.1,270,303,359.9):
                matrix,size=transform(800,600,exif,0,-angle)
                q=np.array([[300,250],[500,250],[500,350],[300,350]],float)
                corrected=points(q,matrix)
                # Actual independently scaled preview-to-canvas mapping.
                scales=np.array([0.435,0.4341]);offset=np.array([21.3,17.8])
                clicks=corrected*scales+offset
                recovered=points((clicks-offset)/scales,np.linalg.inv(matrix))
                np.testing.assert_allclose(recovered,q,atol=1e-9)
                # Identity follows each corner across rotation, including 180°.
                np.testing.assert_allclose(points(recovered,matrix),corrected,atol=1e-9)

    def test_corrected_order_at_arbitrary_angle(self):
        for angle in (17.25,137.8,180,221.1,303,359.9):
            matrix,size=transform(800,600,1,0,-angle)
            cx,cy=np.array(size)/2
            corrected=np.array([[cx-70,cy-20],[cx+70,cy-18],[cx+65,cy+20],[cx-65,cy+18]])
            original=points(corrected,np.linalg.inv(matrix))
            self.assertEqual(validate(original,800,600,matrix),[])
            self.assertTrue(validate(np.roll(original,2,axis=0),800,600,matrix))
            self.assertTrue(validate(original[[0,2,1,3]],800,600,matrix))

    def test_bounds_nan_and_degenerate(self):
        m=np.eye(3)
        for q in ([[0,0]]*4,[[0,0],[900,0],[900,20],[0,20]],[[0,0],[100,0],[100,20],[float('nan'),20]]):
            self.assertTrue(validate(q,800,600,m))

    def test_backup_preserves_previous_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'annotations.json'
            write_json(p,{'status':'pending'})
            write_json(p,{'status':'approved'})
            backups=list((p.parent/'backups').glob('*.json'))
            self.assertEqual(len(backups),1)
            self.assertEqual(json.loads(backups[0].read_text()),{'status':'pending'})


if __name__=='__main__':unittest.main()
