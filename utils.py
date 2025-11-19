import arcpy # type: ignore
import cv2 # type: ignore
import numpy as np  
import matplotlib.pyplot as plt # type: ignore
from collections import deque


def Raster2BinaArr(path):
    '''
    input: (raster)
    output: (binary array)
    '''
    # read => convert to gray array
    lc_raster = arcpy.Raster(path)
    lc_array = arcpy.RasterToNumPyArray(lc_raster)
    lc_array = lc_array.transpose(1,2,0)    
    lc_array_gray = ( cv2.cvtColor(lc_array, cv2.COLOR_RGB2GRAY) * 255 ).astype(np.uint8) 
    _, bin_image = cv2.threshold(lc_array_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bin_image



#####################



def flood_fill(image, visited, region_map, r, c, color, region_id):
    """
    BFS flood fill to label a region starting from pixel (r,c).
    Updates `visited` and `region_map` in place.
    """
    rows, cols = image.shape
    q = deque()
    q.append((r, c))
    visited[r, c] = True
    region_map[r, c] = region_id
    
    while q:
        x, y = q.popleft()
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:  # 4-connectivity
            nx, ny = x + dx, y + dy
            if 0 <= nx < rows and 0 <= ny < cols:
                if not visited[nx, ny] and image[nx, ny] == color:
                    visited[nx, ny] = True
                    region_map[nx, ny] = region_id
                    q.append((nx, ny))

def build_regions_dict(region_map):
    """
    Converts a labeled `region_map` into a dictionary:
    region_id -> list of pixel coordinates
    """
    regions = {}
    rows, cols = region_map.shape
    for r in range(rows):
        for c in range(cols):
            rid = region_map[r, c]
            regions.setdefault(rid, []).append((r, c))
    return regions

def segmentRegions(image):
    """
    Segments a 2D array into connected regions.
    
    Input:
        image : 2D numpy array
    Output:
        dict: {region_id: list of (row, col) coordinates}
    """
    rows, cols = image.shape
    visited = np.zeros_like(image, dtype=bool)
    region_map = np.zeros_like(image, dtype=int)
    region_id = 1  # start IDs from 1

    for r in range(rows):
        for c in range(cols):
            if not visited[r, c]:
                flood_fill(image, visited, region_map, r, c, image[r, c], region_id)
                region_id += 1

    regions = build_regions_dict(region_map)
    return regions


########################################



def GenMaskByRegionId(image_shape,region_pixels_ids):
    '''
    input: (list of tuples : (r,c) => represent id for pixels)
    output: (mask array for the region)
    '''
    mask = np.zeros(image_shape, dtype=np.uint8)
    for r, c in region_pixels_ids:
        mask[r, c] = 1
    return 1 - mask


##########################################

def applyMaskOnRaster(raster_arr, mask):
    '''
    input: 
        raster_path: array represent the raster
        mask: numpy array of 0/1 same shape as raster

    output:
        filtered raster (ArcPy Raster object)
    '''
    return raster_arr * mask

##########################################



def inheritSpatialInfo(original, filterd_minya):

    original = arcpy.Raster(original)
    lower_left = arcpy.Point(original.extent.XMin, original.extent.YMin)
    cell_width = original.meanCellWidth
    cell_height = original.meanCellHeight

    # Cordinate Reference System
    sr = original.spatialReference

    # Convert Numpy Array to raster
    filterd_minya_raster = arcpy.NumPyArrayToRaster(
        filterd_minya,
        lower_left,
        cell_width,
        cell_height,
        value_to_nodata=0 
    )

    # Give it the original projection
    arcpy.DefineProjection_management(filterd_minya_raster, sr)

    return filterd_minya_raster


###############################################


def get_AOI(raster):
    extent_poly = raster.extent.polygon
    arcpy.CopyFeatures_management(extent_poly, "aoi/aoi.shp")



#####################################################


def to_urban_raster(raster_path, output_path):
    binary_lc_arr = Raster2BinaArr(raster_path)
    regions_dict = segmentRegions(binary_lc_arr)
    desert_mask = GenMaskByRegionId(binary_lc_arr.shape, regions_dict[1])
    filterd_minya = desert_mask * binary_lc_arr
    filterd_minya_raster = inheritSpatialInfo(raster_path,filterd_minya)
    filterd_minya_raster.save(f"{output_path}/processed.tif")