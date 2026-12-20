import numpy as np
import depthai as dai


def make_preview(points, colors, source, maximum=20000):
    valid = np.flatnonzero(np.isfinite(points).all(axis=1) & (points[:, 2] > 0))
    keep = valid[::max(1, int(np.ceil(len(valid)/maximum)))]
    xyz = np.ascontiguousarray(points[keep], dtype=np.float32)
    rgba = np.ascontiguousarray(colors[keep], dtype=np.uint8)
    result = dai.PointCloudData()
    result.setPointsRGB(xyz, rgba)
    result.setWidth(len(keep))
    result.setHeight(1)
    result.setColor(True)
    if len(keep):
        result.updateBoundingBox()
    else:
        for axis in ('X', 'Y', 'Z'):
            getattr(result, 'setMin'+axis)(0.)
            getattr(result, 'setMax'+axis)(0.)
    result.setTimestamp(source.getTimestamp())
    result.setSequenceNum(source.getSequenceNum())
    result.setInstanceNum(source.getInstanceNum())
    return result
