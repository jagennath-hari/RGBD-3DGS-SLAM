// Small fixes for Viser 1.1.1's WebGL client. Fail visibly if the pin changes.
import { readFileSync, writeFileSync } from "node:fs";

function replace(file, before, after) {
    const source = readFileSync(file, "utf8");
    if (source.split(before).length !== 2) {
        throw new Error(`Check client compatibility in ${file}`);
    }
    writeFileSync(file, source.replace(before, after));
}

// Three.js computes a 3D bounding sphere even for the screen-space splat quad.
// Give its XY corners a zero Z, and let the shader cull individual splats.
replace("src/Splatting/GaussianSplatsHelpers.ts",
    "new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]),\n      2,",
    "new Float32Array([-2,-2,0, 2,-2,0, 2,2,0, -2,2,0]), 3,");
replace("src/Splatting/GaussianSplats.tsx",
    "geometry={meshProps.geometry}", "geometry={meshProps.geometry} frustumCulled={false}");

// Allow the control panel to finish replacing the previous preview image.
replace("src/components/Image.tsx",
    "URL.revokeObjectURL(image_url);", "setTimeout(() => URL.revokeObjectURL(image_url), 250);");
