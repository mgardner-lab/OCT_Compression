"""Small numerical examples with independently known answers."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from octstudy.statistics import METRICS, endpoint_arrays, predictions, weighted_auc
from octstudy.codec import interpolate


class NumericalTests(unittest.TestCase):
    def test_auc_ties_and_multiplicities(self):
        y=np.array([0,1,0,1],bool);scores=np.array([.1,.5,.5,.9])
        w=np.array([[1,1,1,1],[2,1,3,2],[1,0,1,0]],float)
        result=weighted_auc(y,scores,w)
        for row,value in zip(w[:2],result[:2]):
            numerator=sum(row[i]*row[j]*(float(scores[i]>scores[j])+.5*float(scores[i]==scores[j]))
                          for i in np.flatnonzero(y) for j in np.flatnonzero(~y))
            self.assertAlmostEqual(value,numerator/(row[y].sum()*row[~y].sum()))
        self.assertTrue(np.isnan(result[2]))

    def test_cancelling_errors_and_wrong_to_wrong(self):
        # Reference labels [0,1,1,0]; compressed labels [1,0,2,0].
        reference=np.array([0,1,1,0]);compressed=np.array([1,0,2,0]);y=np.array([0,0,0,0])
        score=np.stack([np.eye(3)[reference],np.eye(3)[compressed]],axis=2)
        e=dict(Scores=score,TruthIndex=y,Threshold=np.array(np.nan),
               BPP=np.ones((4,2)),Bytes=np.array([[100,20]]*4))
        values=endpoint_arrays(e,np.array([0,0,1,1]),np.array([[2,0],[0,2]],float),np.ones(4))
        point=dict(zip(METRICS,values[0,1]))
        self.assertEqual(point['SwitchRate'],.75)
        self.assertEqual(point['AccuracyChange'],0)
        self.assertEqual(point['CorrectToWrong'],.25)
        self.assertEqual(point['WrongToCorrect'],.25)
        self.assertEqual(point['WrongWrongSwitch'],.25)
        self.assertEqual(point['ByteSaving'],.8)
        self.assertEqual(point['GroupAnySwitch'],1)

    def test_frozen_binary_threshold(self):
        s=np.array([[[.6,.4],[.4,.6]],[[.4,.3],[.6,.7]]])
        e=dict(Scores=s,Threshold=np.array(.6))
        np.testing.assert_array_equal(predictions(e),[[0,1],[1,1]])

    def test_interpolation_does_not_extrapolate(self):
        x=np.array([[1.,4.],[2.,8.]])
        y=np.array([[10.,30.],[10.,30.]])
        np.testing.assert_allclose(interpolate(x,y,2.,True),[20.,10.])
        self.assertTrue(np.isnan(interpolate(x,y,.5,True)).all())


if __name__=='__main__':unittest.main()
