"""AudioAnalizer: local-only, criteria-agnostic speech analysis."""

from audioanalizer import _pkgmap, _scidoc, _tfimport

# before anything imports transformers: its import maps packages to distributions, 2.7 s a run (_pkgmap),
# and reads its whole models folder twice for its lazy modules, 1.3 s a run (_tfimport); before anything
# imports scipy.signal: its import rewrites 639 docstrings, 0.35 s a run and again in the prosody child (_scidoc)
_pkgmap.install()
_tfimport.install()
_scidoc.install()

from audioanalizer.schema.output import SCHEMA_VERSION, AnalysisOutput

__version__ = "0.1.0"
__all__ = ["SCHEMA_VERSION", "AnalysisOutput", "__version__"]
