'''
Standalone IFS simulation code
MJ Rizzo and the IFS team

Originally inspired by T. Brandt's code for CHARIS
'''

from matplotlib.colors import LogNorm

from crispy.configs._paths import calibration_write_dir
from crispy.tools.imgtools import gausspsf
from crispy.tools.locate_psflets import transform
import numpy as np
from astropy.io import fits as pyf
import time
import os
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from crispy.tools.image import Image
from crispy.tools.lenslet import processImagePlane, propagateLenslets
from crispy.tools.spectrograph import createAllWeightsArray, selectKernel, loadKernels
from crispy.tools.detector import rebinDetector
from crispy.tools.plotting import plotKernels
from crispy.tools.reduction import testReduction, lstsqExtract, intOptimalExtract
import multiprocessing
from crispy.tools.par_utils import Task, Consumer
from crispy.tools.wavecal import get_sim_hires
from scipy.interpolate import interp1d
import glob
import astropy.units as u
from astropy.stats import sigma_clipped_stats

from crispy.tools.initLogger import getLogger
log = getLogger('crispy')


def polychromeIFS(par, inWavelist, inputcube,
                  name='detectorFrame',
                  parallel=True,
                  QE=True,
                  wavelist_endpts=None,
                  dlambda=None,
                  lam_arr=None,
                  wavecalDir=None,
                  noRot=False,
                  dx=0.0,
                  upsample=3,  # need to make this part of the header in the templates  <-- What does this comment mean? -Evan
                  npix=13,
                  nlam=10,
                  order=3
                  ):
    '''
    Propagates an input cube through the Integral Field Spectrograph

    Parameters
    ----------
    par :   Parameter instance
            with at least the key IFS parameters, interlacing and scale
    inWavelist : list of floats
            List of wavelengths in nm corresponding to the center of each bin
    inputcube : Image
            or HDU. data is 3D ndarray with first dimension the same length as lamlist
            header needs to contain the 'PIXSIZE' and 'LAM_C' keywords 
    name: string
            Name of the output file (without .fits extension)
    parallel: boolean
            Whether to use parallel computing for this (recommended)
    QE: boolean
            Whether to take into account wavelength-dependent detector QE (from file defined in par.QE)
    wavelist_endpts: list of floats
            List of the wavelengths in nm corresponding to the endpoints of the bins (array has to be one longer than wavelist)
    dlambda: float
            In case all the bins have the same size, use this parameter in nm. Replaces wavelist_endpts if set
    lam_arr: list of floats
            Temporary input vector of the wavelengths used to construct the polychrome. This is necessary in order to construct
            the wavelength calibration files. If the bandpass changes, one needs to pass an array of wavelengths covering the
            new bandpass.
    wavecal: string
        This can be used to add a distortion already measured from lab data, for example.
        Put in there the full folder name where we can find a 'lamsol.dat' file.
    noRot: boolean
        A rarely used option that allows to NOT rotate the input cube, if we want to simulate sending
        a input map aligned with the lenslets

    Returns
    -------
    detectorFrame : 2D array
            Return the detector frame
    '''

    par.makeHeader()
    par.hdr.append(('comment', ''), end=True)
    par.hdr.append(('comment', '*' * 60), end=True)
    par.hdr.append(('comment', '*' * 22 + ' IFS Simulation ' + '*' * 18), end=True)
    par.hdr.append(('comment', '*' * 60), end=True)
    par.hdr.append(('comment', ''), end=True)

    # Grab some information about pixel size and center wavelength
    try:
        input_sampling = inputcube.header['PIXSIZE']  # must be in units of Lambda/D
        input_wav = inputcube.header['LAM_C'] * 1000.  # must be in units of nanometers
    except BaseException:
        log.error('Missing header information in input file')
        raise

    # If the input wavelength list is an astropy.Quantity object, extract the values in nanometers
    if isinstance(inWavelist, u.Quantity):
        wavelist = inWavelist.to(u.nm).value
    else:
        # assume the provided values have units of nanometers
        wavelist = inWavelist

    ######################################################################
    # Calculate sampling ratio to resample rotated image and match the lenslet sampling
    ######################################################################

    par.pixperlenslet = par.lenslet_sampling / (input_sampling * input_wav / par.lenslet_wav)
    log.info('The number of input pixels per lenslet is %f' % par.pixperlenslet)
    par.hdr.append(
        ('SCALE',
         par.pixperlenslet,
         'Factor by which the input slice is rescaled'), 
        end=True)

    nframes = inputcube.data.shape[0]
    # Variable for storing weight maps for each wavelength slice (currently unused)
    allweights = None 

    if inputcube.data.shape[0] != len(wavelist):
        log.error('Number of wavelengths does not match the number of input cube slices')

    ######################################################################
    # Create cube that is corrected for QE and rebinning error, if necessary
    ######################################################################
    waveList, interpolatedInputCube = prepareCube(par, wavelist, inputcube, QE=QE)  # TODO rename all occurences of 'interpolatedInputCube' to 'processedInputCube'

    ######################################################################
    # Initializing an array of times for performance monitoring
    ######################################################################
    t = {'Start': time.time()}

    if not par.gaussian:
        log.info('Using templates PSFLets')
    else:
        log.info('Using PSFlet gaussian approximation')

    ######################################################################
    # Allocate arrays that will get filled in later, make sure you have abundant memory
    ######################################################################
    finalFrame = np.zeros((par.npix * par.pxperdetpix, par.npix * par.pxperdetpix))
    polyimage = np.zeros((len(waveList), par.npix * par.pxperdetpix, par.npix * par.pxperdetpix))

    ######################################################################
    # Determine wavelength endpoints if they were not already calculated
    ######################################################################
    if wavelist_endpts is None:
        log.warning('Assuming slices are evenly spread in wavelengths')
        if len(waveList) > 1:
            dlam = waveList[1] - waveList[0]
            wavelist_endpts = np.zeros(len(waveList) + 1)
            wavelist_endpts[:-1] = waveList - dlam / 2.
            wavelist_endpts[-1] = waveList[-1] + dlam / 2.
        else:
            if dlambda is None:
                log.error('No bandwidth specified')
            else:
                wavelist_endpts = np.array(
                    [waveList[0] - dlambda / 2., waveList[0] + dlambda / 2.])
    else:
        log.warning('Assuming endpoints wavelist is given')

    ######################################################################
    # Load template PSFLets
    ######################################################################
    # Note: lam_arr needs to be provided the first time you create monochromatic flats!
    if lam_arr is None:
        lam_arr = np.loadtxt(os.path.join(par.wavecalDir, "lamsol.dat"))[:, 0]

    # List to store high-resolution PSF arrays for each wavelength
    high_res_arrays = []  
    if par.gaussian:
        for i in range(len(lam_arr)):
            high_res_array = get_sim_hires(par, lam_arr[i])  # TODO rename all occurences of this variable to 'high_res_array'
            high_res_arrays += [high_res_array]
        log.info('Creating Gaussian PSFLet templates')
        upsample = 10
    else:
        try:
            hires_list = np.sort(glob.glob(os.path.join(par.wavecalDir, 'hires_psflets_lam???.fits')))
            high_res_arrays = [pyf.getdata(filename) for filename in hires_list]
            log.info('Loaded PSFLet templates')
        except BaseException:
            log.error('Failed loading the PSFLet templates')
            raise

    # Reinitialize the input cube, which we will fill out one layer (wavelength) at a time
    inputCube = []

    # Fill out the polyimage array
    if not parallel:
        for i in range(len(waveList)):
            # Process and rotate the image plane for this wavelength slice, 
            # then scale by wavelength bin width for flux conservation
            imagePlaneRot = (wavelist_endpts[i + 1] - wavelist_endpts[i]) * \
                processImagePlane(par, interpolatedInputCube.data[i], noRot)
            inputCube += [imagePlaneRot]
            polyimage[i] = propagateLenslets(par,
                                             imagePlaneRot,
                                             wavelist_endpts[i],
                                             wavelist_endpts[i + 1],
                                             high_res_arrays,
                                             lam_arr,
                                             upsample,
                                             nlam,
                                             npix,
                                             order,
                                             dx)
    else:
        # WARNING: This hand-rolled multiprocessing.Process + Queue pattern is known to
        # sometimes hang on Windows due to pickling and process-spawn issues.
        # TODO: Upgrade to concurrent.futures.ThreadPoolExecutor as done in wavecal.py
        # (makeHires/makePolychrome), which avoids these issues via thread-based parallelism.
        tasks = multiprocessing.Queue()
        results = multiprocessing.Queue()
        ncpus = multiprocessing.cpu_count()
        consumers = [Consumer(tasks, results) for i in range(ncpus)]
        for w in consumers:
            w.start()

        for i in range(len(waveList)):
            imagePlaneRot = (wavelist_endpts[i + 1] - wavelist_endpts[i]) * \
                processImagePlane(par, interpolatedInputCube.data[i], noRot)
            inputCube += [imagePlaneRot]
            tasks.put(Task(i, propagateLenslets, (par, imagePlaneRot, wavelist_endpts[i], wavelist_endpts[i + 1], high_res_arrays, lam_arr, upsample, nlam, npix, order, dx)))

        for i in range(ncpus):
            tasks.put(None)
        for i in range(len(waveList)):
            index, poly = results.get()
            polyimage[index] = poly

    if par.saveRotatedInput or par.savePoly or par.saveDetector:
        os.makedirs(par.exportDir, exist_ok=True)
    if par.saveRotatedInput:
        Image(data=np.array(inputCube), header=par.hdr).write(os.path.join(par.exportDir, 'imagePlaneRot.fits'))
    if par.savePoly:
        Image(data=polyimage, header=par.hdr).write(os.path.join(par.exportDir, name + 'poly.fits'))
    detectorFrame = np.sum(polyimage, axis=0)

    if par.pxperdetpix != 1.:
        detectorFrame = rebinDetector(par, detectorFrame, clip=False)
    if par.saveDetector:
        Image(data=detectorFrame, header=par.hdr).write(os.path.join(par.exportDir, name + '.fits'))
    log.info('Done.')
    t['End'] = time.time()
    log.info("Performance: %d seconds total" % (t['End'] - t['Start']))

    return detectorFrame


def reduceIFSMap(
        par,
        IFSimageName,
        method='optext',
        smoothbad=True,
        name=None,
        hires=False,
        dy=3,
        save_outputs=True,
        fitbkgnd=True,
        specialPolychrome=None,
        returnall=False,
        niter=10,
        pixnoise=None,
        medsub=True,
        normpsflets=False,
        gain=0.5,
        data_cube_bandpass_nm=None,
        data_cube_ROI_side_length_lenslets=None):
    '''
    Main reduction function

    Uses various routines to extract an IFS detector map into a spectral-spatial cube.

    Parameters
    ----------
    par :   Parameter instance
            Contains all IFS parameters
    IFSimageName : string or 2D ndarray
            Path of image file, of 2D ndarray.
    method : 'lstsq', 'lstsq_conv', 'RL', 'RL_conv', 'optext', 'sum'
            Method used for reduction.
            'lstsq': use the knowledge of the PSFs at each location and each wavelength and fits
            the microspectrum as a weighted sum of these PSFs in the least-square sense. Can weigh the data by its variance.
            'lstsq_conv': preferred least-squares variant; iterative fit that refines the noise model each pass.
            'RL', 'RL_conv': legacy Richardson-Lucy deconvolution modes.
            'optext': use a matched filter to appropriately weigh each pixel and assign the fluxes, making use of the inverse
            wavlength calibration map. Then remap each microspectrum onto the desired wavelengths
            'sum': like 'optext' but simply sums the pixels in each microspectrum instead of matched-filtering them.
    smoothbad: bool, optional (default True)
            Passed through to the extraction routine as ``smoothandmask``. If True, smooth the extracted cube over
            bad lenslets and replace masked spectral values with inverse-variance-weighted neighbors.
    name: string, optional (default None)
            Base name used for the output reduced-cube files when ``IFSimageName`` is a 2D ndarray rather than a
            filepath. If None, a timestamp is used instead. Ignored when ``IFSimageName`` is a string, in which case
            the input filename is used instead.
    hires: bool, optional (default False)
            Only used for the 'lstsq'-family methods. If True, also build an upsampled ("hi-res") reconstruction of
            the detector image using high-resolution PSFlet models.
    dy: int, optional (default 3)
            Only used for the 'lstsq'-family methods. Half-width (in pixels) of the rectangular cutout extracted
            around each PSFlet in the polychrome image.
            #TODO, this is a good candidate variable for renaming repo-wide. Maybe "cutout_height_halfwidth"?
    save_outputs: bool, optional (default True)
            If True, write the extracted cube and associated products to disk as FITS files under
            ``par.exportDir``. If False, skip all disk writes and only return the result in memory. Applies to
            every extraction method.
    fitbkgnd: bool, optional (default True)
            Only used for the 'lstsq'-family methods. If True, fit a uniform ("DC") background offset under each
            microspectrum.
    specialPolychrome: array-like or None, optional (default None)
            Only used for the 'lstsq'-family methods. If provided, use this custom polychrome PSFlet basis instead of
            loading one from disk.
    returnall: bool, optional (default False)
            Only used for the 'lstsq'-family methods. If True, return a 3-tuple ``(cube, model, resid)`` where
            ``model`` is the reconstructed detector image and ``resid`` is the data minus the model, instead of just
            ``cube``.
    niter: int, optional (default 10)
            Only used for the iterative 'lstsq'-family methods ('lstsq_conv', 'RL_conv'). Number of iterations for
            the fit.
    pixnoise: float or None, optional (default None)
            Only used for the 'lstsq'-family methods. Constant per-pixel noise term (variance floor) added to the
            modeled photon variance. If None, uses the sigma-clipped standard deviation of the input image squared.
    medsub: bool, optional (default True)
            If True, subtract the sigma-clipped median of the input image from the image before extraction.
    normpsflets: bool, optional (default False)
            Only used for the 'lstsq'-family methods. If True, normalize each PSFlet in the basis to unit sum before
            fitting. Not generally recommended.
    gain: float, optional (default 0.5)
            Only used for the 'lstsq'-family methods. Detector gain (ADU/photoelectron), applied to convert raw
            detector units to photoelectrons before fitting (and converted back afterwards).
    data_cube_bandpass_nm: two-element list/tuple or None, optional (default None)
            Only used for the 'lstsq'-family methods. Optional speed-up that limits the wavelength range actually
            fit by shrinking the wavelength axis of the main reduction loops. Specify as
            ``[bandpass_desired_min, bandpass_desired_max]`` in nanometers. The output cube keeps the full
            wavelength-axis length of the calibration bandpass; wavelength bins outside the requested range are
            not fit and are set to NaN (zero inverse variance), the same NaN-padding convention used by
            ``data_cube_ROI_side_length_lenslets`` below. The bins that ARE fit will not land exactly on the
            requested endpoints, but the fit range is guaranteed to encompass the requested range. Both endpoints
            must fall within the wavelength-calibration bandpass (the full lamsol sweep range) or a ValueError is
            raised. Intended for testing, where the illuminated bandpass is often much narrower than the full
            wavecal sweep that otherwise sets the (expensive) wavelength-bin count.
    data_cube_ROI_side_length_lenslets: int or None, optional (default None)
            Only used for the 'lstsq'-family methods. Optional speed-up that limits the spatial extent of the
            reduction to a square region of lenslets, centered on the center of the microlens array, by shrinking
            the lenslet grid the main reduction loops iterate over. Specify as an integer number of lenslets per
            side; e.g. 11 spans lenslet indices [-5, +5] in both directions about the MLA center. The output cube
            keeps the full lenslet-array spatial dimensions (par.nlens x par.nlens); lenslets outside the region of
            interest are set to NaN. Intended for testing, where the user may only need to cover a smaller portion
            of the imaging space.

    Returns
    -------
    cube: 3D ndarray
        Reduced IFS cube

    '''
    start = time.time()

    # reset header (in the case where we do simulation followed by extraction)
    if 'CALDIR' in par.hdr:
        pass
    else:
        par.hdr.append(('comment', ''), end=True)
        par.hdr.append(('comment', '*' * 60), end=True)
        par.hdr.append(('comment', '*' * 22 + ' Cube Extraction ' + '*' * 21), end=True)
        par.hdr.append(('comment', '*' * 60), end=True)
        par.hdr.append(('comment', ''), end=True)
        par.hdr.append(
            ('R', par.R, 'Spectral resolution of final cube'), end=True)
        calibration_name = os.path.basename(os.path.normpath(par.wavecalDir))
        par.hdr.append(('CALDIR', calibration_name, 'Directory of wavelength solution'), end=True)

    if isinstance(IFSimageName, str):
        IFSimage = Image(filename=IFSimageName)
        reducedName = os.path.splitext(IFSimageName.split(os.sep)[-1])[0]
    else:
        IFSimage = Image(data=IFSimageName)
        if name is None:
            reducedName = time.strftime("%Y%m%d-%H%M%S")
        else:
            reducedName = name

    mean, median, std = sigma_clipped_stats(IFSimage.data, sigma=3.0, maxiters=5)
    log.info("Mean, median, std: {:}".format((mean, median, std)))
    par.hdr.append(('MEAN', mean, 'Mean of image'), end=True)
    par.hdr.append(('MED', median, 'Median of image'), end=True)
    par.hdr.append(('STD', std, 'Std of image'), end=True)

    if medsub:
        IFSimage.data -= median
        par.hdr.append(('MEDSUB', True, 'Subtract median from image'), end=True)
        log.info('Subtracting median from image')
    else:
        par.hdr.append(('MEDSUB', False, 'Subtract median from image'), end=True)

    if pixnoise is None:
        pixnoise = std**2

    # The scope-limiting speed-ups are only implemented for the 'lstsq'-family methods (the slow
    # path these arguments were designed to accelerate). Fail loudly rather than silently ignoring
    # them for 'optext'/'sum'.
    if method not in ['lstsq', 'lstsq_conv', 'RL', 'RL_conv']:
        if data_cube_bandpass_nm is not None or data_cube_ROI_side_length_lenslets is not None:
            raise ValueError(
                "data_cube_bandpass_nm and data_cube_ROI_side_length_lenslets are only supported "
                "for the 'lstsq'-family methods, not method={!r}.".format(method))

    if save_outputs:
        os.makedirs(par.exportDir, exist_ok=True)

    if method in ['lstsq', 'lstsq_conv', 'RL', 'RL_conv']:
        log.info("Using least-squares extraction method")
        reducedName += '_red_' + method
        cube = lstsqExtract(
            par,
            os.path.join(par.exportDir, reducedName),
            IFSimage,
            smoothandmask=smoothbad,
            hires=hires,
            dy=dy,
            save_outputs=save_outputs,
            fitbkgnd=fitbkgnd,
            specialPolychrome=specialPolychrome,
            returnall=returnall,
            mode=method,
            niter=niter,
            pixnoise=pixnoise,
            normpsflets=normpsflets,
            gain=gain,
            show_chisq_plot=True,
            lenslet_index_for_detailed_fit=None,
            data_cube_bandpass_nm=data_cube_bandpass_nm,
            data_cube_ROI_side_length_lenslets=data_cube_ROI_side_length_lenslets)
    elif method == 'optext':
        log.info("Using optimal extraction method")
        reducedName += '_red_optext'
        cube = intOptimalExtract(par, os.path.join(par.exportDir, reducedName), IFSimage, smoothandmask=smoothbad, save_outputs=save_outputs)
    elif method == 'sum':
        log.info("Using sum extraction method")
        reducedName += '_red_sum'
        cube = intOptimalExtract(par, os.path.join(par.exportDir, reducedName), IFSimage, smoothandmask=smoothbad, sum=True, save_outputs=save_outputs)

    else:
        log.info("Method not found")

    log.info('Elapsed time: %fs' % (time.time() - start))

    return cube


def reduceIFSMapList(
        par,
        IFSimageNameList,
        method='optext',
        parallel=True,
        smoothbad=True):
    '''
    Main reduction function

    Uses various routines to extract an IFS detector map into a spectral-spatial cube.

    Parameters
    ----------
    par :   Parameter instance
            Contains all IFS parameters
    IFSimageNameList : list
            List of strings containing the paths to the image files
    method : 'lstsq', 'optext'
            Method used for reduction.
            'lstsq': use the knowledge of the PSFs at each location and each wavelength and fits
            the microspectrum as a weighted sum of these PSFs in the least-square sense. Can weigh the data by its variance.
            'optext': use a matched filter to appropriately weigh each pixel and assign the fluxes, making use of the inverse
            wavlength calibration map. Then remap each microspectrum onto the desired wavelengths
    parallel: bool, optional (default True)
            Whether to reduce the images in ``IFSimageNameList`` in parallel across CPUs (one image per worker
            process), rather than sequentially in a for loop.
    smoothbad: bool, optional (default True)
            Passed through to the extraction routine as ``smoothandmask``. If True, smooth the extracted cube over
            bad lenslets and replace masked spectral values with inverse-variance-weighted neighbors.

    '''
    # reset header (in the case where we do simulation followed by extraction)
    # par.makeHeader()
    start = time.time()

    if 'CALDIR' in par.hdr:
        pass
    else:
        par.hdr.append(('comment', ''), end=True)
        par.hdr.append(('comment', '*' * 60), end=True)
        par.hdr.append(('comment', '*' * 22 + ' Cube Extraction ' + '*' * 21), end=True)
        par.hdr.append(('comment', '*' * 60), end=True)
        par.hdr.append(('comment', ''), end=True)
        par.hdr.append(('R', par.R, 'Spectral resolution of final cube'), end=True)
        calibration_name = os.path.basename(os.path.normpath(par.wavecalDir))
        par.hdr.append(('CALDIR', calibration_name, 'Directory of wavelength solution'), end=True)

    os.makedirs(par.exportDir, exist_ok=True)
    if parallel:
        # WARNING: This hand-rolled multiprocessing.Process + Queue pattern is known to
        # sometimes hang on Windows due to pickling and process-spawn issues.
        # TODO: Upgrade to concurrent.futures.ThreadPoolExecutor as done in wavecal.py
        # (makeHires/makePolychrome), which avoids these issues via thread-based parallelism.
        tasks = multiprocessing.Queue()
        results = multiprocessing.Queue()
        ncpus = multiprocessing.cpu_count()
        consumers = [Consumer(tasks, results) for i in range(ncpus)]
        for w in consumers:
            w.start()

        # you call the function here, with all its arguments in a list
        for i in range(len(IFSimageNameList)):
            IFSimage = Image(filename=IFSimageNameList[i])
            reducedName = os.path.splitext(IFSimageNameList[i].split('/')[-1])[0]
            if method == 'lstsq':
                reducedName += '_red_lstsq'
                tasks.put(Task(i, lstsqExtract, (par, os.path.join(par.exportDir, reducedName), IFSimage, smoothbad)))
            elif method == 'optext':
                reducedName += '_red_optext'
                tasks.put(Task(i, intOptimalExtract, (par, os.path.join(par.exportDir, reducedName), IFSimage, smoothbad)))
            else:
                log.info("Method not found")

        for i in range(ncpus):
            tasks.put(None)

        for i in range(len(IFSimageNameList)):
            index, result = results.get()

    else:
        for i in range(len(IFSimageNameList)):
            IFSimage = Image(filename=IFSimageNameList[i])
            reducedName = os.path.splitext(IFSimageNameList[i].split('/')[-1])[0]
            if method == 'lstsq':
                reducedName += '_red_lstsq'
                cube = lstsqExtract(par, os.path.join(par.exportDir, reducedName), IFSimage, smoothbad)
            elif method == 'optext':
                reducedName += '_red_optext'
                cube = intOptimalExtract(par, os.path.join(par.exportDir, reducedName), IFSimage, smoothbad)
            else:
                log.info("Method not found")
    log.info('Elapsed time: %fs' % (time.time() - start))


def getQE(par, wavelist):
    if isinstance(par.QE, (str, os.PathLike)):
        loadQE = np.loadtxt(os.path.join(par.codeRoot, par.QE))
        QEinterp = interp1d(loadQE[:, 0], loadQE[:, 1])
        QEvals = QEinterp(wavelist)
    else:
        if hasattr(wavelist, '__len__'):
            QEvals = par.QE * np.ones(len(wavelist))
        else:
            QEvals = par.QE
    return QEvals


def prepareCube(par, wavelist, incube, QE=True, adjustment=1.0):
    '''
    Processes input cubes

    #TODO Improve this docstring. 
    # What kind of processing is done exactly? Just a quantum efficiency (QE) correction and multiplication by some "adjustment" factor?
    # The function that called this said that some wavelength resampling might need to be done, but I see no wavelength resampling happening here. 
    '''

    # TODO is 'INSLICES' deprecated? Are there any instances where a header card by such a name would be added to 'par'?
    if 'INSLICES' not in par.hdr:
        par.hdr.append(('INSLICES', len(wavelist), 'Number of wavelengths in input cube'), end=True)
        par.hdr.append(('ADJUST', adjustment, 'Adjustment factor for rebinning error'), end=True)

    inputcube = Image(data=incube.data.copy(), header=incube.header)
    if QE:
        QEvals = getQE(par, wavelist)

        if "APPLYQE" not in par.hdr:
            par.hdr.append(('APPLYQE', QE, 'Applied quantum efficiency?'), end=True)
            par.hdr.append(('QEFILE', par.QE, 'QE file/value used'), end=True)
        for i in range(len(wavelist)):
            inputcube.data[i] *= QEvals[i]
        # print(QEvals)

    # adjust for small error in rebinning function #TODO explain what the origin of this "small error" might be. 
    inputcube.data *= adjustment
    outcube = Image(data=inputcube.data, header=inputcube.header)
    return wavelist, outcube


def createWavecalFiles(par, lamlist, dlam=1., flux=None, background=0.0):
    '''
    Creates a set of monochromatic IFS images to be used in wavelength calibration step

    Parameters
    ----------
    par:   Parameter instance
            Contains all IFS parameters
    lamlist: list or array of floats
            List of discrete wavelengths in nm at which to create a monochromatic flat
    dlam:  float
            Width in nm of the small band for each of the monochromatic wavelengths.
            Default is 1 nm. This has no effect unless we are trying to add any noise.
    flux: float
            Number of counts per lenslet. If a noiseless
            image is preferred, leave this to None
    background: float
            Adds Poisson-distributed background to the image. Leave to None to ignore.

    Notes
    -----
    This function populates the fields par.lamlist and par.filelist which are subsequently
    used by the buildcalibrations function. If this createWavecalFiles is not called, the
    two fields need to be populated manually with the set of files and wavelengths that
    you want to use for the calibration.

    '''

    wavecal_dir = calibration_write_dir(par)
    os.makedirs(wavecal_dir, exist_ok=True)
    par.saveDetector = False
    inputCube = np.ones((1, 512, 512), dtype=float)
    inCube = pyf.HDUList(pyf.PrimaryHDU(inputCube))
    inCube[0].header['LAM_C'] = 0.5 * (lamlist[-1] + lamlist[0]) / 1000.
    inCube[0].header['PIXSIZE'] = 0.1
    filelist = []

    for wav in lamlist:
        # note the argument lam_arr, necessary when computing things for the
        # first time
        detectorFrame = polychromeIFS(
            par=par,
            inWavelist=[wav],
            inputcube=inCube[0],
            dlambda=dlam,
            parallel=False,
            lam_arr=lamlist)
        if flux is not None:
            detectorFrame /= getQE(par, wav) * (par.lenslet_sampling / inCube[0].header['PIXSIZE'])**2
            detectorFrame = np.random.poisson(flux * detectorFrame + background)
        filename = os.path.join(wavecal_dir, 'det_%3d.fits' % (wav))
        filelist.append(filename)
        Image(data=detectorFrame, header=par.hdr).write(filename, overwrite=True)
    par.lamlist = lamlist
    par.filelist = filelist
    return filelist


def quickMonochromatic(par=None,
                       fwhm=2.0,
                       coefs=None,
                       Dx=0.0,
                       Dy=0.0,
                       flux=1.0,
                       gsize=5,
                       order=3,
                       nlens=108,
                       npix=1024,
                       returnCoords=False):
    '''
    Quickly simulates a monochromatic detector frame by dropping a Gaussian PSFlet at each lenslet's
    (undispersed) centroid location, without going through the full polychromeIFS propagation.

    Parameters
    ----------
    par: Parameter instance or None, optional (default None)
            Contains all IFS parameters. Used to derive ``coefs``, ``nlens``, and ``npix`` (from ``par.pitch``,
            ``par.pixsize``, ``par.philens``, ``par.nlens`` and ``par.npix``) when those are not supplied directly.
            Must be provided if ``coefs`` is None.
    fwhm: float, optional (default 2.0)
            Full width at half maximum, in detector pixels, of the Gaussian PSFlet placed at each lenslet location.
    coefs: array-like or None, optional (default None)
            Flattened polynomial-transform coefficients (as used by ``crispy.tools.locate_psflets.transform``) that
            map lenslet grid indices to detector (x, y) coordinates. If None, these are computed from ``par``
            (assuming no dispersion, i.e. a simple rotated/scaled undispersed lenslet grid) offset by ``Dx``/``Dy``.
    Dx: float, optional (default 0.0)
            Offset in detector pixels added to the x centroid of the lenslet grid. Only used when ``coefs`` is None
            and is derived from ``par``.
    Dy: float, optional (default 0.0)
            Offset in detector pixels added to the y centroid of the lenslet grid. Only used when ``coefs`` is None
            and is derived from ``par``.
    flux: float, optional (default 1.0)
            Peak flux (in counts) multiplying each Gaussian PSFlet placed on the detector.
    gsize: int, optional (default 5)
            Half-size, in detector pixels, of the square cutout used to render each Gaussian PSFlet. The full cutout
            is ``2*gsize`` pixels across.
    order: int, optional (default 3)
            Order of the polynomial transform used to convert lenslet grid indices into detector coordinates (see
            ``coefs`` above and ``crispy.tools.locate_psflets.transform``).
    nlens: int, optional (default 108)
            Number of lenslets across the array. Overridden by ``par.nlens`` if ``par`` is provided.
    npix: int, optional (default 1024)
            Number of pixels across the detector. Overridden by ``par.npix`` if ``par`` is provided.
    returnCoords: bool, optional (default False)
            If True, also return the (x, y) detector coordinates of each lenslet centroid.

    Returns
    -------
    detectorFrame: 2D ndarray
            Simulated monochromatic detector frame. Only returned (along with ``(Xc, Yc)`` if ``returnCoords`` is
            True); the function currently falls through to an implicit ``None`` if ``returnCoords`` is False.

    '''

    if coefs is None:
        if par is None: 
            raise
        else:
            scale = par.pitch / par.pixsize
            cphi = np.cos(par.philens)
            sphi = np.sin(par.philens)
            Xcoefs = np.array([par.npix // 2 + Dx, cphi * scale, 0.0, 0., -sphi * scale, 0.0, 0.0, 0.0, 0.0, 0.0])
            Ycoefs = np.array([par.npix // 2 + Dy, sphi * scale, 0.0, 0., cphi * scale, 0.0, 0.0, 0.0, 0.0, 0.0])
            coefs = np.concatenate([Xcoefs, Ycoefs])

    if par is not None:
        nlens = par.nlens
        npix = par.npix

    xindx = np.arange(-nlens / 2, nlens / 2) + 1
    xindx, yindx = np.meshgrid(xindx, xindx)

    Xc, Yc = transform(xindx, yindx, order, coefs)

    lx = npix + 2 * gsize
    detectorFrame = np.zeros((lx, lx))
    ry = np.reshape(Yc, -1)
    rx = np.reshape(Xc, -1)
    for i in range(len(ry)):
        yi = ry[i] + gsize
        xi = rx[i] + gsize
        xmin = int(xi) - gsize
        xmax = xmin + 2 * gsize
        ymin = int(yi) - gsize
        ymax = ymin + 2 * gsize
        if ymin > 0 and xmin > 0 and xmax < lx and ymax < lx:
            dx = xi - np.floor(xi) + 0.5
            dy = yi - np.floor(yi) + 0.5
            detectorFrame[ymin:ymax, xmin:xmax] += flux * gausspsf(size=2 * gsize, fwhm=fwhm, offx=-dx, offy=-dy)

    detectorFrame = detectorFrame[gsize:-gsize, gsize:-gsize]
    if returnCoords:
        return detectorFrame, (Xc, Yc)


def visualize_IFS_cube(cube_data, lam_midpts=None, scale='linear'):
    """Interactive slider viewer for a reduced IFS spectral cube.

    Parameters
    ----------
    cube_data : ndarray, shape (n_wav, ny, nx)
        3-D spectral cube as returned by reduceIFSMap (cube.data).
    lam_midpts : array-like
        Wavelength (nm) corresponding to each slice along axis 0.
    scale : string
        Initial normalization method for the color scale. Options include 'linear' and 'log'.
    """
    if scale not in ('linear', 'log'):
        raise ValueError(f"Unsupported scale: {scale}")

    n_slices = cube_data.shape[0] if lam_midpts is None else len(lam_midpts)
    initial_slice = 0

    fig, ax = plt.subplots(figsize=(8, 7))
    plt.subplots_adjust(bottom=0.18)

    # Offset each slice so min > 0, needed whenever log scale is used. Avoid all-NaN slices.
    cube_log = np.zeros_like(cube_data)
    for i in range(len(cube_data)):
        slice_min = np.nanmin(cube_data[i])
        if np.isfinite(slice_min):
            cube_log[i] = cube_data[i] - slice_min + 1E-10
        else:
            cube_log[i] = np.nan

    state = {'scale': scale}

    def _get_slice_data(idx):
        return cube_log[idx] if state['scale'] == 'log' else cube_data[idx]

    def _get_valid_vmin_vmax(slice_data):
        """Compute vmin/vmax, handling all-NaN slices by returning safe defaults.

        The fallback must be strictly positive: LogNorm raises "Invalid vmin or vmax"
        for vmin <= 0, and this fallback is used for both linear and log scales.
        """
        vmin_val = np.nanpercentile(slice_data, 1)
        vmax_val = np.nanmax(slice_data)
        if not (np.isfinite(vmin_val) and np.isfinite(vmax_val)) or vmin_val >= vmax_val:
            vmin_val, vmax_val = 1E-10, 1.0
        return vmin_val, vmax_val

    initial_data = _get_slice_data(initial_slice)
    vmin, vmax = _get_valid_vmin_vmax(initial_data)
    norm = LogNorm(vmin=vmin, vmax=vmax) if scale == 'log' else None

    image_display = ax.imshow(initial_data, cmap='gist_heat', origin='lower', norm=norm)
    colorbar = plt.colorbar(image_display, ax=ax)
    ax.set_xlabel('Lenslet Index')
    ax.set_ylabel('Lenslet Index')
    if lam_midpts is not None:
        title_text = f'IFS Cube View\nSlice {initial_slice} / {n_slices - 1}  ({lam_midpts[initial_slice]:.1f} nm)'
    else:
        title_text = f'IFS Cube View\nSlice {initial_slice} / {n_slices - 1}'
    ax.set_title(title_text)

    slider_ax = plt.axes([0.2, 0.07, 0.6, 0.03])
    wavelength_slider = Slider(
        ax=slider_ax, label='Slice', valmin=0, valmax=n_slices - 1,
        valinit=initial_slice, valstep=1)

    button_ax = plt.axes([0.81, 0.02, 0.12, 0.04])
    scale_button = Button(button_ax, 'Log' if scale == 'linear' else 'Linear')

    def _apply_scale(idx):
        slice_data = _get_slice_data(idx)
        vmin, vmax = _get_valid_vmin_vmax(slice_data)
        image_display.set_data(slice_data)
        if state['scale'] == 'log':
            image_display.set_norm(LogNorm(vmin=vmin, vmax=vmax))
        else:
            image_display.set_norm(None)
            image_display.set_clim(vmin=vmin, vmax=vmax)
        if lam_midpts is not None:
            ax.set_title(f'IFS Cube View\nSlice {idx} / {n_slices - 1}  ({lam_midpts[idx]:.1f} nm)')
        else:
            ax.set_title(f'IFS Cube View\nSlice {idx} / {n_slices - 1}')
        fig.canvas.draw_idle()

    def _update(val):
        _apply_scale(int(wavelength_slider.val))

    def _toggle_scale(event):
        if state['scale'] == 'linear':
            state['scale'] = 'log'
            scale_button.label.set_text('Linear')
        else:
            state['scale'] = 'linear'
            scale_button.label.set_text('Log')
        _apply_scale(int(wavelength_slider.val))

    wavelength_slider.on_changed(_update)
    scale_button.on_clicked(_toggle_scale)

    # Prevent garbage collection
    fig._ifs_slider = wavelength_slider
    fig._ifs_button = scale_button

    plt.show(block=False)
    return fig, ax, wavelength_slider
