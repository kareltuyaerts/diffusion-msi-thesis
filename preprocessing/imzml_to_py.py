# Transform .imzml file to matrix
# Melanie NIJS

# load python: module load Python/3.11.5-GCCcore-13.2.0

import numpy as np
import xml.etree.ElementTree as ET
from collections import namedtuple
import time
import os
import gc
import sys 
import multiprocessing as mp


def correction(signal):
    median = np.nanmedian(signal)
    signal -= median
    signal[signal < 0] = 0
    return signal
 
# iterating over directory and subdirectory to get desired result
def convert(path, path_save, mz_dtype_file, intensities_dtype_file, dtype, dataset_name, low_mz=None, high_mz=None):
    # giving file extensions
    ext = ('.imzML')
    if not os.path.exists(path_save):
        os.makedirs(path_save)
    
    with mp.Pool(processes=mp.cpu_count()) as pool:
        # iterating over directory and subdirectory to get desired result
        for r, d, f in os.walk(path):
            for name in f:
                if name.endswith(ext):
                    fname = os.path.join(r, os.path.splitext(name)[0])
                    start = time.time()
                    print('.imzML and .ibd file = ', fname)
                    
                    # read .imzl file and extract pixels and spectra
                    hupostr = '{http://psi.hupo.org/ms/mzml}'
                    spectrumtup = namedtuple('spectrumtup', ['x', 'y', 'mzs', 'intensities'])
                    datatup = namedtuple('datatup', ['length', 'encoded', 'offset'])
                    
                    def spectrum2dict(e):
                        x = None
                        y = None
                        scanlist = e.find(hupostr + 'scanList')
                        scan = scanlist.find(hupostr + 'scan')
                        for cvpar in scan.iter(hupostr + 'cvParam'):
                            if cvpar.attrib['name'] == 'position x':
                                x = int(cvpar.attrib['value'])
                            if cvpar.attrib['name'] == 'position y':
                                y = int(cvpar.attrib['value'])
                        bdlst = e.find(hupostr + 'binaryDataArrayList').findall(hupostr + 'binaryDataArray')
                        mzselem, spectelem = bdlst  # fixme: not robust enough, mzarray not necessarily first
                        for cvpar in mzselem.iter(hupostr + 'cvParam'):
                            if cvpar.attrib['name'] == 'external array length':
                                mzlength = int(cvpar.attrib['value'])
                            if cvpar.attrib['name'] == 'external encoded length':
                                mzencoded = int(cvpar.attrib['value'])
                            if cvpar.attrib['name'] == 'external offset':
                                mzoffset = int(cvpar.attrib['value'])
                        mzs = datatup(length=mzlength, encoded=mzencoded, offset=mzoffset)
                        for cvpar in spectelem.iter(hupostr + 'cvParam'):
                            if cvpar.attrib['name'] == 'external array length':
                                intlength = int(cvpar.attrib['value'])
                            if cvpar.attrib['name'] == 'external encoded length':
                                intencoded = int(cvpar.attrib['value'])
                            if cvpar.attrib['name'] == 'external offset':
                                intoffset = int(cvpar.attrib['value'])
                        intensities = datatup(length=intlength, encoded=intencoded, offset=intoffset)
                        return spectrumtup(x=x, y=y, mzs=mzs, intensities=intensities)
                    
                    def save_data(high_mz=None, low_mz=None):
                        xmltree = ET.parse(fname + '.imzML')
                        xmlroot = xmltree.getroot()
                        runkey = '{http://psi.hupo.org/ms/mzml}run'
                        run = xmlroot.find(runkey)
                        spectrumlistkey = '{http://psi.hupo.org/ms/mzml}spectrumList'
                        spectrumlist = run.find(spectrumlistkey)
                        spectrumkey = '{http://psi.hupo.org/ms/mzml}spectrum'
                        spectraelems = spectrumlist.findall(spectrumkey)
                        
                        imzml_data = list(map(spectrum2dict, spectraelems))
                        print("mapped imzml data")
                        
                        # sample a subset of spectra to determine mz range
                        print("Determining mz range...")
                        sample_size = min(100, len(imzml_data))  # Take a sample of 100 spectra (or less if fewer available)
                        sample_indices = np.linspace(0, len(imzml_data)-1, sample_size, dtype=int)
                        
                        # min/max m/z values from subset of spectra
                        min_mzs = []
                        max_mzs = []
                        shapes = []
                        
                        for idx in sample_indices:
                            x = imzml_data[idx]
                            mz = np.memmap(filename=fname + '.ibd', dtype=mz_dtype_file, mode='r', 
                                        offset=x.mzs.offset, shape=(x.mzs.length,))
                            min_mzs.append(np.min(mz))
                            max_mzs.append(np.max(mz))
                            shapes.append(mz.shape[0])
                            del mz  # delete to free memory
                        
                        # determine m/z range
                        if high_mz is None:
                            high_mz = max(max_mzs)
                        if low_mz is None:
                            low_mz = min(min_mzs)
                        
                        # determine shape
                        shape = int(np.round(np.mean(shapes)))
                        print(f'Measured spectra are between {min(min_mzs)} Da and {max(max_mzs)} Da.')
                        
                        # make m/z vector
                        mz_vector = np.arange(shape) / (shape - 1) * (high_mz - low_mz) + low_mz
                        
                        # get positions for row2grid
                        row2grid = np.array([(p.x, p.y) for p in imzml_data], dtype=int)
                        
                        # make output file using memory-mapped array
                        output_file = f"{path_save}/{os.path.splitext(name)[0]}_noTIC_matrix.npy"
                        print(f"Creating output file {output_file}")
                        
                        # make a memory-mapped output file
                        data_matrix = np.lib.format.open_memmap(
                            output_file, mode='w+', dtype=dtype if dtype != None else np.float32, 
                            shape=(len(imzml_data), shape)
                        )
                        
                        # process in batches
                        batch_size = 500  
                        num_batches = (len(imzml_data) + batch_size - 1) // batch_size
                        
                        print(f"Processing {len(imzml_data)} spectra in {num_batches} batches")
                        
                        for batch_idx in range(num_batches):
                            start_idx = batch_idx * batch_size
                            end_idx = min((batch_idx + 1) * batch_size, len(imzml_data))
                            print(f"Processing batch {batch_idx+1}/{num_batches} (spectra {start_idx}-{end_idx-1})")
                            
                            for i in range(start_idx, end_idx):
                                # process one spectrum at a time
                                x = imzml_data[i]
                                
                                # read intensity data
                                intensity = np.memmap(filename=fname + '.ibd', dtype=intensities_dtype_file, 
                                                    mode='r', offset=x.intensities.offset, 
                                                    shape=(x.intensities.length,))
                                
                                # convert and correct intensity
                                intensity_data = intensity.copy() # dont modify memmap
                                intensity_data = correction(intensity_data)
                                
                                if np.isclose(np.sum(intensity_data), 0, atol=1e-4):
                                    intensity_data = np.ones_like(intensity_data, dtype=data_matrix.dtype)
                                
                                data_matrix[i, :] = intensity_data
                                
                                del intensity, intensity_data
                            
                            # garbage collection after each batch
                            gc.collect()
                            print(f"Completed batch {batch_idx+1}/{num_batches}")
                        
                        # flush changes to disk
                        data_matrix.flush()
                        
                        # save
                        print("Saving row2grid and mz_vector")
                        np.save(f"{path_save}/{dataset_name}_row2grid.npy", row2grid)
                        np.save(f"{path_save}/{dataset_name}_mz_vector.npy", 
                            mz_vector if dtype == mz_vector.dtype else dtype(mz_vector))
                        
                        print('Shape matrix =', (len(imzml_data), shape))
                        
                        # cleanup
                        del data_matrix
                        gc.collect()
                                
                    save_data(high_mz=high_mz, low_mz=low_mz)
                            
                    # Uncomment to save memory (removes the imzML and ibd files after convertion)
                    # os.remove(f'{path}/{name.replace(".imzML", ".ibd")}')
                    # os.remove(f'{path}/{name}')
                    end = time.time()
                    timeVal = end - start
                    print('finished in ' + str(timeVal) + ' seconds.')
                    
if __name__ == '__main__':
    
    dataset_name = sys.argv[1]

    # sample = 'DMSI0005_F894CPH_LipidNeg_IMZML-008'
    path = f'/scratch/leuven/368/vsc36868/thesis/data/unzipped_datasets'
    path_save = f'/scratch/leuven/368/vsc36868/thesis/data/numpy_results/{dataset_name}'
    mz_dtype_file = 'float64'
    intensities_dtype_file = 'float32'
    dtype = np.float32
    
    convert(path, path_save, mz_dtype_file, intensities_dtype_file, dtype, dataset_name)
    
    