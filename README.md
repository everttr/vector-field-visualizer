# Vector Field Visualizer

## About

A Blender Add-on for visualizing & manipulating vector field data, with a focus on streamline generation.

## Installation

- Download repository as a .zip
- In Blender, Navigate to: *Preferences -> Add-ons*
- Under the top right dropdown click: *Install from Disk*
- Select the downloaded .zip file

## Features

### *Vector Fields*
- A vector field object type (through custom properties on a point cloud object)
- Importing and exporting vector field data to/from disk
- Generation of new vector fields with white noise, Blender noise, or a user-defined texture
- Grid-based visualization of vector fields (customizable through geometry nodes)
- Mutation & animation of vector field data through pre-built or user-defined modifiers
- Support for both 2D & 3D data

### *Streamlines*
- Streamline generation for arbitrary evaluated vector fields
- Implementations on both the CPU and GPU for both random and grid-based seeding
- Bézier-curve output for easy interpolation & modification
- A view-dependent algorithm with maximizes expressiveness and minimizes occlusion of streamlines for a given camera's perspective
    - Adapted from the paper: *View Point Evaluation and Streamline Filtering for Flow Visualization* by Lee et al.

## Usage

The UI is designed to integrate with the your existing workflows, and features should be located where you'd expect them to be. The functionality of the add-on is found in these three locations:

- **Add Object menu**: for creating a vector field object in a scene
- **Object Data tab**: for generating streamlines managing an active vector field
- **Modifiers tab**: for modification of a vector field's data or grid visualization
