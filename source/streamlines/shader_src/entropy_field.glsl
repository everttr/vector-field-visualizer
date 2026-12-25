// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
// (but I'm choosing to put these ones here specifically)
#define TAU 6.28318530717958647692
#define SQRT2 1.414213562373095048801
#define TWOSQRT2 2.828427124746190097603
#define SQ3O2 0.866025403784438646763 // sqrt(3)/2
#define TWOSQ3O2 1.732050807568877293527 // also known as: root 3
#define EPSILON 0.000001

int hist_xy_index(vec3 p)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.x, v.y)), vec2(1.0, 0.0)));
    if (v.y < 0.0)
        angle = TAU - angle;

    // Place in the box for that angle
    return int(trunc(HISTOGRAM_LEN * angle / TAU));
}
int hist_xz_index(vec3 p)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.x, v.z)), vec2(1.0, 0.0)));
    if (v.z < 0.0)
        angle = TAU - angle;

    // Place in the box for that angle
    return int(trunc(HISTOGRAM_LEN * angle / TAU));
}
int hist_yz_index(vec3 p)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.y, v.z)), vec2(1.0, 0.0)));
    if (v.z < 0.0)
        angle = TAU - angle;

    // Place in the box for that angle
    return int(trunc(HISTOGRAM_LEN * angle / TAU));
}

void main()
{
    uvec3 global_id = gl_GlobalInvocationID;
    uvec3 entropy_dims = uvec3(imageSize(entropy));
    // Don't compute outside of bounds
    if (global_id.x >= entropy_dims.x || global_id.y >= entropy_dims.y || global_id.z >= entropy_dims.z)
        return;

    // Scaler for all samples (we're using grid-space for this one)
    vec3 s = vec3(1.0, 1.0, 1.0) / vec3(entropy_dims);

    // Center position of sampling, (0, 1)
    // (importantly, this is the center of each 3D "grid cell", not each point
    vec3 center = s * (vec3(global_id) + vec3(0.5, 0.5, 0.5));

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
    // radius=1 : weight=2 : points=16
    // radius=2 : weight=1 : points=16
    float total_weight = 4.0 + 2.0 * (16.0 + 16.0);
    float radius0entr = 4.0 / total_weight;
    float radius1entr = 2.0 / total_weight;
    float radius2entr = 1.0 / total_weight;
    histogramXY[hist_xy_index(center)] += radius0entr;
    histogramXY[hist_xy_index(center + s * vec3( 1.0, 0.0, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(-1.0, 0.0, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( 0.0, 1.0, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( 0.0,-1.0, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( SQRT2, SQRT2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( SQRT2,-SQRT2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(-SQRT2, SQRT2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(-SQRT2,-SQRT2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( SQ3O2,   0.5, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( SQ3O2,  -0.5, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(-SQ3O2,   0.5, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(-SQ3O2,  -0.5, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(   0.5, SQ3O2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(   0.5,-SQ3O2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(  -0.5, SQ3O2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3(  -0.5,-SQ3O2, 0.0))] += radius1entr;
    histogramXY[hist_xy_index(center + s * vec3( 2.0, 0.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(-2.0, 0.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( 0.0, 2.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( 0.0,-2.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( TWOSQRT2, TWOSQRT2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( TWOSQRT2,-TWOSQRT2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(-TWOSQRT2, TWOSQRT2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(-TWOSQRT2,-TWOSQRT2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( TWOSQ3O2,      1.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3( TWOSQ3O2,     -1.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(-TWOSQ3O2,      1.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(-TWOSQ3O2,     -1.0, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(      1.0, TWOSQ3O2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(      1.0,-TWOSQ3O2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(     -1.0, TWOSQ3O2, 0.0))] += radius2entr;
    histogramXY[hist_xy_index(center + s * vec3(     -1.0,-TWOSQ3O2, 0.0))] += radius2entr;

    histogramXZ[hist_xz_index(center)] += radius0entr;
    histogramXZ[hist_xz_index(center + s * vec3( 1.0, 0.0, 0.0))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(-1.0, 0.0, 0.0))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( 0.0, 0.0, 1.0))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( 0.0, 0.0,-1.0))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( SQRT2, 0.0, SQRT2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( SQRT2, 0.0,-SQRT2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(-SQRT2, 0.0, SQRT2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(-SQRT2, 0.0,-SQRT2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( SQ3O2, 0.0,   0.5))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( SQ3O2, 0.0,  -0.5))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(-SQ3O2, 0.0,   0.5))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(-SQ3O2, 0.0,  -0.5))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(   0.5, 0.0, SQ3O2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(   0.5, 0.0,-SQ3O2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(  -0.5, 0.0, SQ3O2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3(  -0.5, 0.0,-SQ3O2))] += radius1entr;
    histogramXZ[hist_xz_index(center + s * vec3( 2.0, 0.0, 0.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(-2.0, 0.0, 0.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( 0.0, 0.0, 2.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( 0.0, 0.0,-2.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( TWOSQRT2, 0.0, TWOSQRT2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( TWOSQRT2, 0.0,-TWOSQRT2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(-TWOSQRT2, 0.0, TWOSQRT2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(-TWOSQRT2, 0.0,-TWOSQRT2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( TWOSQ3O2, 0.0,      1.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3( TWOSQ3O2, 0.0,     -1.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(-TWOSQ3O2, 0.0,      1.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(-TWOSQ3O2, 0.0,     -1.0))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(      1.0, 0.0, TWOSQ3O2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(      1.0, 0.0,-TWOSQ3O2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(     -1.0, 0.0, TWOSQ3O2))] += radius2entr;
    histogramXZ[hist_xz_index(center + s * vec3(     -1.0, 0.0,-TWOSQ3O2))] += radius2entr;

    histogramYZ[hist_yz_index(center)] += radius0entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 1.0, 0.0))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-1.0, 0.0))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 0.0, 1.0))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 0.0,-1.0))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, SQRT2, SQRT2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, SQRT2,-SQRT2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-SQRT2, SQRT2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-SQRT2,-SQRT2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, SQ3O2,   0.5))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, SQ3O2,  -0.5))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-SQ3O2,   0.5))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-SQ3O2,  -0.5))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,   0.5, SQ3O2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,   0.5,-SQ3O2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,  -0.5, SQ3O2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,  -0.5,-SQ3O2))] += radius1entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 2.0, 0.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-2.0, 0.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 0.0, 2.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, 0.0,-2.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, TWOSQRT2, TWOSQRT2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, TWOSQRT2,-TWOSQRT2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-TWOSQRT2, TWOSQRT2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-TWOSQRT2,-TWOSQRT2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, TWOSQ3O2,      1.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0, TWOSQ3O2,     -1.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-TWOSQ3O2,      1.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,-TWOSQ3O2,     -1.0))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,      1.0, TWOSQ3O2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,      1.0,-TWOSQ3O2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,     -1.0, TWOSQ3O2))] += radius2entr;
    histogramYZ[hist_yz_index(center + s * vec3(0.0,     -1.0,-TWOSQ3O2))] += radius2entr;


    // Write normalized to output buffer
    float entropy_val = 0;
    for (i = 0; i < HISTOGRAM_LEN; ++i)
        if (histogramXY[i] > EPSILON)
            entropy_val += histogramXY[i] * log2(histogramXY[i]);
        if (histogramXZ[i] > EPSILON)
            entropy_val += histogramXZ[i] * log2(histogramXZ[i]);
        if (histogramYZ[i] > EPSILON)
            entropy_val += histogramYZ[i] * log2(histogramYZ[i]);
    entropy_val = -entropy_val / log2(float(HISTOGRAM_LEN)) / 3.0;
    imageStore(entropy, ivec3(global_id), vec4(entropy_val, 0, 0, 0));
}