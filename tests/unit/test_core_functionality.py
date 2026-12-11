"""
Core CRISPY Functionality Tests 🧪

Basic tests for CRISPY core components that should work reliably.
"""

from pathlib import Path

import pytest
import numpy as np


class TestImageClass:
    """Test the CRISPY Image class 📸"""
    
    @pytest.mark.smoke
    def test_image_creation(self, sample_image_data):
        """Test creating an Image object ✨"""
        from crispy.tools.image import Image
        
        img = Image(data=sample_image_data)
        assert img.data is not None
        assert img.data.shape == sample_image_data.shape
        assert np.array_equal(img.data, sample_image_data)
    
    def test_image_statistics(self, crispy_image):
        """Test basic image statistics 📊"""
        # Basic statistics should work
        mean_val = np.mean(crispy_image.data)
        std_val = np.std(crispy_image.data)
        
        assert mean_val > 0
        assert std_val > 0
        assert crispy_image.data.shape == (64, 64)


class TestParameterLoading:
    """Test parameter loading for different configurations ⚙️"""
    
    @pytest.mark.working
    @pytest.mark.smoke
    def test_wfirst_params_loading(self, crispy_root_dir):
        """Load WFIRST parameters and locate the wavelength reference file."""
        from crispy.configs.WFIRST import params

        wfirst_params = params.Params(codeRoot=str(crispy_root_dir / "crispy"))
        assert wfirst_params.R == 50
        assert wfirst_params.nlens == 108
        assert wfirst_params.pinhole is False

        wavelength_solution = Path(wfirst_params.wavecalDir) / "lamsol.dat"
        assert wavelength_solution.is_file(), f"Missing WFIRST wavelength solution: {wavelength_solution}"

    @pytest.mark.smoke
    def test_wfirst_bundled_data(self):
        from astropy.io import fits
        from crispy.configs.WFIRST.params import Params
        from crispy.IFS import getQE

        par = Params()
        assert Path(par.exportDir) == Path.cwd() / "SimResults"
        qe = getQE(par, [650, 700])
        assert np.all((0 < qe) & (qe <= 1))
        calibration = Path(par.wavecalDir)
        assert np.loadtxt(calibration / "lamsol.dat").shape[0] > 1
        with fits.open(calibration / "PSFloc.fits") as hdus:
            assert len(hdus) > 1

    def test_bundled_calibration_write_requires_override(self):
        from crispy.configs.WFIRST.params import Params
        from crispy.IFS import createWavecalFiles

        with pytest.raises(ValueError, match="outside the CRISPY package"):
            createWavecalFiles(Params(), [650])
    
    def test_pisces_params_loading(self, pisces_params):
        """Test loading PISCES parameters 🎯"""
        assert pisces_params is not None
        assert hasattr(pisces_params, 'R')
        assert hasattr(pisces_params, 'nlens')
        
        # Check expected values
        assert pisces_params.R == 70
        assert pisces_params.nlens == 108
        assert pisces_params.pinhole is True  # PISCES uses pinhole
    
    def test_output_directories_exist(self, wfirst_params):
        """Test that output directories are created 📁"""
        import os
        assert os.path.exists(wfirst_params.exportDir)
        assert os.path.exists(wfirst_params.unitTestsOutputs)


class TestBasicImports:
    """Test that all critical imports work 📦"""
    
    @pytest.mark.smoke
    def test_crispy_imports(self):
        """Test basic CRISPY imports ✅"""
        # These should all work
        from crispy.tools.image import Image
        from crispy.tools.initLogger import getLogger
        from crispy.configs.WFIRST import params
        from crispy.IFS import polychromeIFS
        
        # Test logger
        log = getLogger('test')
        assert log is not None
    
    @pytest.mark.smoke
    def test_scientific_imports(self):
        """Check that the scientific libraries and required APIs can be imported."""
        import numpy as np
        import scipy
        import matplotlib
        import astropy
        import photutils
        
        # Test specific imports that caused issues
        from photutils.detection import DAOStarFinder
        from photutils.centroids import centroid_com
        from astropy.io import fits
    
    def test_numpy_types(self):
        """Test that numpy types work correctly 🔢"""
        # Test that our np.int32 fixes work
        arr1 = np.zeros((10, 10), np.int32)
        arr2 = np.ones(100).astype(np.int32)
        
        assert arr1.dtype == np.int32
        assert arr2.dtype == np.int32
