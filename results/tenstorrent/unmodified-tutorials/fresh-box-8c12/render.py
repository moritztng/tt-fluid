import sys
from paraview.simple import OpenFOAMReader, GetActiveViewOrCreate, Show, ColorBy, ResetCamera, SaveScreenshot, servermanager
r = OpenFOAMReader(FileName=sys.argv[1])
r.MeshRegions = ["internalMesh"]
r.UpdatePipelineInformation()
t = list(r.TimestepValues) if r.TimestepValues else [0.0]
r.UpdatePipeline(t[-1])
blk = servermanager.Fetch(r).GetBlock(0)
print("PARAVIEW times=%s cells=%d U|max|=%.4f" % (t, blk.GetNumberOfCells(), blk.GetCellData().GetArray("U").GetMaxNorm()))
v = GetActiveViewOrCreate("RenderView")
v.ViewTime = t[-1]
s = Show(r, v)
ColorBy(s, ("CELLS", "U", "Magnitude"))
s.RescaleTransferFunctionToDataRange(True)
ResetCamera()
SaveScreenshot(sys.argv[2], v, ImageResolution=[1600, 500])
print("PARAVIEW wrote", sys.argv[2])
