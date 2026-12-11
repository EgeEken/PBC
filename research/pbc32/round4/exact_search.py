import experiments as exp
import learned_filler as lf
from fast_features import features
from grid_range import Range
from grid_rans import Rans

class ExactSearch:
    @classmethod
    def compress_stream(cls,image,config=None,**kwargs):
        old=lf.extract_features;lf.extract_features=features
        try:yield from exp.Experiment.compress_stream.__func__(cls,image,config,**kwargs)
        finally:lf.extract_features=old

class Exact(ExactSearch,exp.CLASSES['C']):pass
class RangeExact(ExactSearch,Range):pass
class RansExact(ExactSearch,Rans):pass
exp.CLASSES.update(exact=Exact,rangeexact=RangeExact,ransexact=RansExact)
