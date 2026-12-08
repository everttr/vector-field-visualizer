// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
// (but I'm choosing to put these ones here specifically)
#define TAU 6.28318530717958647692
#define SQRT2 1.414213562373095048801
#define TWOSQRT2 2.828427124746190097603
#define SQ3O2 0.866025403784438646763 // sqrt(3)/2
#define TWOSQ3O2 1.732050807568877293527 // also known as: root 3

void add_to_histogram_xy(float histogram[HISTOGRAM_LEN], vec3 p, float entr)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.x, v.y)), vec2(1.0, 0.0)));
    if (v.y < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[int(trunc(HISTOGRAM_LEN * angle / TAU))] += entr;
}
void add_to_histogram_xz(float histogram[HISTOGRAM_LEN], vec3 p, float entr)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.x, v.z)), vec2(1.0, 0.0)));
    if (v.z < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[int(trunc(HISTOGRAM_LEN * angle / TAU))] += entr;
}
void add_to_histogram_yz(float histogram[HISTOGRAM_LEN], vec3 p, float entr)
{
    // Compute angle
    vec3 v = vec3(texture(vf_data, p));
    float angle = acos(dot(normalize(vec2(v.y, v.z)), vec2(1.0, 0.0)));
    if (v.z < 0.0)
        angle = TAU - angle;

    // Add to histogram based on weight
    histogram[int(trunc(HISTOGRAM_LEN * angle / TAU))] += entr;
}

void main()
{
    uvec3 global_id = gl_GlobalInvocationID;
    uvec3 entropy_dims = uvec3(imageSize(entropy)) - uvec3(1, 1, 1);
    // Don't compute outside of bounds
    if (global_id.x >= entropy_dims.x || global_id.y >= entropy_dims.y || global_id.z >= entropy_dims.z)
        return;

    // Center position of sampling, (0, 1)
    // (importantly, this is the center of each 3D "grid cell", not each point
    vec3 center = (vec3(global_id) + vec3(0.5, 0.5, 0.5)) / vec3(entropy_dims);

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
    radius0entr = radius0entr * log2(radius0entr);
    float radius1entr = 2.0 / total_weight;
    radius1entr = radius1entr * log2(radius1entr);
    float radius2entr = 1.0 / total_weight;
    radius2entr = radius2entr * log2(radius2entr);
    vec3 s = vec3(1.0, 1.0, 1.0) / world_dims;
    add_to_histogram_xy(histogramXY, center, radius0entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 1.0, 0.0, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-1.0, 0.0, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0, 1.0, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0,-1.0, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQRT2, SQRT2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQRT2,-SQRT2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQRT2, SQRT2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQRT2,-SQRT2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQ3O2,   0.5, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQ3O2,  -0.5, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQ3O2,   0.5, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQ3O2,  -0.5, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(   0.5, SQ3O2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(  -0.5, SQ3O2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(   0.5,-SQ3O2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(  -0.5,-SQ3O2, 0.0), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 2.0, 0.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-2.0, 0.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0, 2.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( 0.0,-2.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQRT2, TWOSQRT2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQRT2,-TWOSQRT2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQRT2, TWOSQRT2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQRT2,-TWOSQRT2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQ3O2,      1.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQ3O2,     -1.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQ3O2,      1.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQ3O2,     -1.0, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(      1.0, TWOSQ3O2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(     -1.0, TWOSQ3O2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(      1.0,-TWOSQ3O2, 0.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(     -1.0,-TWOSQ3O2, 0.0), radius2entr);

    add_to_histogram_xz(histogramXZ, center, radius0entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 1.0, 0.0, 0.0), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-1.0, 0.0, 0.0), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0, 1.0), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0,-1.0), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( SQRT2, 0.0, SQRT2), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( SQRT2, 0.0,-SQRT2), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-SQRT2, 0.0, SQRT2), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-SQRT2, 0.0,-SQRT2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQ3O2, 0.0,   0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( SQ3O2, 0.0,  -0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQ3O2, 0.0,   0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-SQ3O2, 0.0,  -0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(   0.5, 0.0, SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(  -0.5, 0.0, SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(   0.5, 0.0,-SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(  -0.5, 0.0,-SQ3O2), radius1entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 2.0, 0.0, 0.0), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-2.0, 0.0, 0.0), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0, 2.0), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( 0.0, 0.0,-2.0), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( TWOSQRT2, 0.0, TWOSQRT2), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3( TWOSQRT2, 0.0,-TWOSQRT2), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-TWOSQRT2, 0.0, TWOSQRT2), radius2entr);
    add_to_histogram_xz(histogramXZ, center + s * vec3(-TWOSQRT2, 0.0,-TWOSQRT2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQ3O2, 0.0,      1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3( TWOSQ3O2, 0.0,     -1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQ3O2, 0.0,      1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(-TWOSQ3O2, 0.0,     -1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(      1.0, 0.0, TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(     -1.0, 0.0, TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(      1.0, 0.0,-TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(     -1.0, 0.0,-TWOSQ3O2), radius2entr);

    add_to_histogram_yz(histogramYZ, center, radius0entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 1.0, 0.0), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-1.0, 0.0), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 0.0, 1.0), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 0.0,-1.0), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, SQRT2, SQRT2), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, SQRT2,-SQRT2), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-SQRT2, SQRT2), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-SQRT2,-SQRT2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0, SQ3O2,   0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0, SQ3O2,  -0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,-SQ3O2,   0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,-SQ3O2,  -0.5), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,   0.5, SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,  -0.5, SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,   0.5,-SQ3O2), radius1entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,  -0.5,-SQ3O2), radius1entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 2.0, 0.0), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-2.0, 0.0), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 0.0, 2.0), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, 0.0,-2.0), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, TWOSQRT2, TWOSQRT2), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0, TWOSQRT2,-TWOSQRT2), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-TWOSQRT2, TWOSQRT2), radius2entr);
    add_to_histogram_yz(histogramYZ, center + s * vec3(0.0,-TWOSQRT2,-TWOSQRT2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0, TWOSQ3O2,      1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0, TWOSQ3O2,     -1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,-TWOSQ3O2,      1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,-TWOSQ3O2,     -1.0), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,      1.0, TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,     -1.0, TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,      1.0,-TWOSQ3O2), radius2entr);
    add_to_histogram_xy(histogramXY, center + s * vec3(0.0,     -1.0,-TWOSQ3O2), radius2entr);

    // Write normalized to output buffer
    float f_entropy = 0;
    for (i = 0; i < HISTOGRAM_LEN; ++i)
        f_entropy += histogramXY[i];
        f_entropy += histogramXZ[i];
        f_entropy += histogramYZ[i];
    f_entropy = -f_entropy / log2(1 + 16 + 16) / 3.0;
    // GLSL only specifies atomic operations on ints, so we must convert them :/
    int i_entropy = int(trunc(f_entropy * ENTROPY_INT_SCALE));
    // This set has to be atomic because all imageStore overloads only work on vec4's
    imageAtomicExchange(entropy, ivec3(global_id), i_entropy);

    // Conditionally write calculated value in the maximum entropy field buffer
    // (the projection matrix is ensured to map all VF coords to a normalized range for at least X & Y)
    vec3 camera_coords = (local_to_camera_mat * vec4(center, 1.0)).xyz;
    ivec2 MEP_size = imageSize(MEP_val);
    ivec2 image_coord = ivec2(int(round(camera_coords.x * MEP_size.x)), int(round(camera_coords.y * MEP_size.y)));
    int i_depth = int(trunc(camera_coords.z * DEPTH_INT_SCALE));
    if (imageAtomicMax(MEP_val, image_coord, i_entropy) < i_entropy)
        // This is still a race condition... but as far as I can tell there's no way
        //  to do an atomic operation on two textures at once, and doing this (imperfect)
        //  operation here is far preferable to a separate per-pixel raytraced MEP pass
        imageAtomicExchange(MEP_depth, image_coord, i_depth);
}