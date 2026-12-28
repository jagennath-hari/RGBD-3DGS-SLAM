"""Guard gsplat 0.1.3 against out-of-bounds tile bins in sparse camera views."""

from importlib.metadata import distribution

package = distribution("gsplat")
if package.version != "0.1.3":
    raise RuntimeError("Review the sparse-view workaround before upgrading gsplat")

# The native binding allocates one row per intersection. Its kernels index
# those rows by tile ID, including empty tiles. Off-trajectory views can have
# fewer intersections than tiles. Build full half-open ranges in that case.
path = package.locate_file("gsplat/utils.py")
source = path.read_text()
original = "    tile_bins = get_tile_bin_edges(num_intersects, isect_ids_sorted)"
replacement = """    num_tiles = tile_bounds[0] * tile_bounds[1]
    if num_intersects < num_tiles:
        ids = isect_ids_sorted >> 32
        boundaries = torch.arange(num_tiles + 1, device=ids.device)
        edges = torch.searchsorted(ids, boundaries, out_int32=True)
        tile_bins = torch.stack((edges[:-1], edges[1:]), dim=1)
    else:
        tile_bins = get_tile_bin_edges(num_intersects, isect_ids_sorted)"""
if replacement not in source:
    if source.count(original) != 1:
        raise RuntimeError("Unexpected gsplat binning code")
    # Replace the installed file without modifying uv's hard-linked wheel cache.
    patched = path.with_suffix(".tmp")
    patched.write_text(source.replace(original, replacement))
    patched.replace(path)
