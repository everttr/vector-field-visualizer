// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
// (but I'm choosing to put these ones here specifically)
#define TAU 6.28318530717958647692
#define SQRT2 1.414213562373095048801
#define TWOSQRT2 2.828427124746190097603

void add_to_histogram_xy(float histogram[], vec3 p, float entr)
{
    // Compute angle
    vec3 v = normalize(vec3(texture(vf_data, p)))
    float angle = acos(dot(v, vec3(1.0, 0.0, 0.0)))
    if (v.y < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[trunc(HISTOGRAM_LEN * angle / TAU)] += entr
}
void add_to_histogram_xz(float histogram[], vec3 p, float entr)
{
    // Compute angle
    vec3 v = normalize(vec3(texture(vf_data, p)))
    float angle = acos(dot(v, vec3(1.0, 0.0, 0.0)))
    if (v.z < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[trunc(HISTOGRAM_LEN * angle / TAU)] += entr
}
void add_to_histogram_yz(float histogram[], vec3 p, float entr)
{
    // Compute angle
    vec3 v = normalize(vec3(texture(vf_data, p)))
    float angle = acos(dot(v, vec3(0.0, 1.0, 0.0)))
    if (v.z < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[trunc(HISTOGRAM_LEN * angle / TAU)] += entr
}

void main()
{
    uvec3 global_id = gl_GlobalInvocationID;
    uvec3 entropy_dims = data_dims - uvec3(1, 1, 1)
    // Don't compute outside of bounds
    if (global_id.x >= entropy_dims.x || global_id.y >= entropy_dims.y || global_id.z >= entropy_dims.z)
        return;

    // Center position of sampling, (0, 1)
    // (importantly, this is the center of each 3D "grid cell", not each point
    vec3 center = (vec3(global_id) + vec3(0.5, 0.5, 0.5)) / vec3(entropy_dims);

    // (this is basically computing "gl_LocalInvocationIndex" -- why isn't this in the spec?)
    uint entropy_index =
       ((gl_WorkGroupID.z * gl_NumWorkGroups.x * gl_NumWorkGroups.y +
         gl_WorkGroupID.y * gl_NumWorkGroups.x +
         gl_WorkGroupID.x) * gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z
        + gl_LocalInvocationIndex);

    // Sample values around starting point in histogram
    // (honestly unsure how to do an evenly distributed 3D polar histogram, so we're doing it axis-aligned)
    float histogramXY[HISTOGRAM_LEN];
    float histogramXZ[HISTOGRAM_LEN];
    float histogramYZ[HISTOGRAM_LEN];
    int i;
    for (i = 0; i < HISTOGRAM_LEN; ++i)
        histogramXY[i] = 0;
        histogramXZ[i] = 0;
        histogramYZ[i] = 0;
    // this is mathematically-improper distribution sampling, but here it is:
    // radius=0 : weight=4 : points=1
    // radius=1 : weight=2 : points=14
    // radius=2 : weight=1 : points=14
    float total_weight = 4.0 + RADIAL_SAMPLES * (14.0 + 14.0)
    float radius0entr = 4.0 / total_weight
    radius0entr = radius0entr * log2(radius0entr)
    float radius1entr = 2.0 / total_weight
    radius1entr = radius1entr * log2(radius1entr)
    float radius2entr = 1.0 / total_weight
    radius2entr = radius2entr * log2(radius2entr)
    vec3 s = vec3(1.0, 1.0, 1.0) / world_dims
    add_to_histogram_xy(histogramXY, center, radius0entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 1.0, 0.0, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-1.0, 0.0, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0, 1.0, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0,-1.0, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( SQRT2, SQRT2, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( SQRT2,-SQRT2, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQRT2, SQRT2, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQRT2,-SQRT2, 0.0), radius1entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 2.0, 0.0, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-2.0, 0.0, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0, 2.0, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0,-2.0, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQRT2, TWOSQRT2, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQRT2,-TWOSQRT2, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQRT2, TWOSQRT2, 0.0), radius2entr)
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQRT2,-TWOSQRT2, 0.0), radius2entr)

    add_to_histogram_xz(histogramXZ, center, radius0entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 1.0, 0.0, 0.0), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-1.0, 0.0, 0.0), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0, 1.0), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0,-1.0), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( SQRT2, 0.0, SQRT2), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( SQRT2, 0.0,-SQRT2), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-SQRT2, 0.0, SQRT2), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-SQRT2, 0.0,-SQRT2), radius1entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 2.0, 0.0, 0.0), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-2.0, 0.0, 0.0), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0, 2.0), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0,-2.0), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( TWOSQRT2, 0.0, TWOSQRT2), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3( TWOSQRT2, 0.0,-TWOSQRT2), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-TWOSQRT2, 0.0, TWOSQRT2), radius2entr)
    add_to_histogram_xz(histogramXZ, center + s * vec3(-TWOSQRT2, 0.0,-TWOSQRT2), radius2entr)

    add_to_histogram_yz(histogramYZ, center, radius0entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 1.0, 0.0), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-1.0, 0.0), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 0.0, 1.0), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 0.0,-1.0), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, SQRT2, SQRT2), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, SQRT2,-SQRT2), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-SQRT2, SQRT2), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-SQRT2,-SQRT2), radius1entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 2.0, 0.0), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-2.0, 0.0), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 0.0, 2.0), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, 0.0,-2.0), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, TWOSQRT2, TWOSQRT2), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0, TWOSQRT2,-TWOSQRT2), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-TWOSQRT2, TWOSQRT2), radius2entr)
    add_to_histogram_yz(histogramYZ, center + s * vec3( 0.0,-TWOSQRT2,-TWOSQRT2), radius2entr)

    // Write normalized to output buffer
    float sum = 0;
    for (i = 0; i < HISTOGRAM_LEN; ++i)
        sum += histogram_xy[i];
        sum += histogram_xz[i];
        sum += histogram_yz[i];
    entropy[entropy_index] = -sum / log2(4 + 14 + 14) / 3.0;
}