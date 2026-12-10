"""Real2Twin: RGB-D image -> object masks -> meshes + poses -> overlay -> MuJoCo scene with the robot.

Modules
    scene_io         load a scene folder (rgb, depth, intrinsics, extrinsics, robot state), save outputs
    segmentation     per-object masks (by object name, or a mask folder)
    text_segmenter   object name -> GroundingDINO boxes -> SAM2 masks -> a VLM picks one
    vlm              one question about one image to a vision-language model (Gemini)
    reconstruction   SAM 3D Objects wrapper (mesh + layout)
    geometry         depth -> pointmap, SAM 3D frames -> OpenCV camera frame
    foundationpose   FoundationPose wrapper: pose of a metric mesh from RGB-D + mask
    pose_refine      optional ICP of a posed mesh to its depth points
    overlay          render posed meshes into the camera, compose and evaluate
    color_match      match mesh colors to the object pixels in the input image
    sim_assets       posed meshes -> MuJoCo object assets (robot frame, mass, CoACD parts)
    mjcf             MuJoCo scene: robosuite robot + objects + the real camera
    simulate         robot state, overlap removal, settling, renders from the real camera
"""
