import glob
import math
import os
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    SetLaunchConfiguration,
    IncludeLaunchDescription
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution, LaunchConfiguration, PythonExpression, \
    ThisLaunchFileDir
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


# --------------------------
# Internal: minimal generic override
# --------------------------
def generate_temp_config(config_path, package_name, kv_pairs):
    """
    Load <package_name>/<config_path>, apply overrides from kv_pairs,
    and write to /tmp/<package_name>/temp_controllers.yaml. Returns the path.
    kv_pairs: list of (dotted_key, raw_value_str)
    """
    pkg_dir = get_package_share_directory(package_name)
    src_path = os.path.join(pkg_dir, config_path)
    dst_path = os.path.join('/tmp', package_name, 'temp_controllers.yaml')
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    with open(src_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}

    for dotted_key, raw_val in kv_pairs:
        parts = [p for p in dotted_key.split('.') if p]
        if len(parts) < 2:
            raise ValueError(
                f"Key '{dotted_key}' is incomplete; expected '<ns>.[ros__parameters.]foo.bar'"
            )
        # Auto-insert ros__parameters right after namespace if omitted
        if parts[1] != 'ros__parameters':
            parts.insert(1, 'ros__parameters')

        try:
            val = yaml.safe_load(raw_val)
        except Exception:
            val = raw_val

        cur = cfg
        for k in parts[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {}
            cur = cur[k]
        cur[parts[-1]] = val

    with open(dst_path, 'w') as f:
        yaml.dump(cfg, f, sort_keys=False)
        print(f"[launch] Temp controllers.yaml written to {dst_path}")

    return dst_path


# --------------------------
# Scene XML generation
# --------------------------
def _get_initial_yaw_rad(policy_path, start_step):
    """
    Load the ONNX policy, query the anchor body's orientation at start_step,
    and return the yaw in radians. Returns 0.0 on any failure.
    """
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(policy_path)
        meta = sess.get_modelmeta().custom_metadata_map
        body_names = meta['body_names'].split(',')
        anchor_name = meta['anchor_body_name']
        anchor_idx = body_names.index(anchor_name)
        obs_size = sess.get_inputs()[0].shape[1]
        result = sess.run(None, {
            'obs': np.zeros((1, obs_size), dtype=np.float32),
            'time_step': np.array([[start_step]], dtype=np.float32)
        })
        out_names = [o.name for o in sess.get_outputs()]
        body_quat_w = result[out_names.index('body_quat_w')][0]  # [N, 4] as (w,x,y,z)
        w, x, y, z = body_quat_w[anchor_idx]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        print(f"[launch] Anchor '{anchor_name}' yaw at step {start_step}: {math.degrees(yaw):.1f} deg")
        return yaw
    except Exception as e:
        print(f"[launch] Warning: could not read yaw from ONNX ({e}), using 0")
        return 0.0


def _build_scene_xml(g1_xml_path, scene_path, output_path, enable_pelvis_collision=False, initial_yaw_rad=0.0):
    """
    Generate a MuJoCo XML that combines the G1 robot with a custom scene mesh.

    Changes from the base g1.xml:
      - meshdir made absolute (base file uses a relative path)
      - Floor geom disabled (contype=0 conaffinity=0)
      - Floor-specific <pair> entries removed from <contact>
      - Foot collision geoms enabled (contype=1 conaffinity=1) via contype/conaffinity bitmask
      - Scene visual mesh added as contype=0 geom (display only)
      - Scene collision part meshes added as contype=1 geoms (collidable)
      - nconmax / njmax bumped to handle dense scene contact
    """
    ET.register_namespace('', '')
    tree = ET.parse(g1_xml_path)
    root = tree.getroot()

    # --- Fix meshdir to absolute path ---
    compiler = root.find('compiler')
    if compiler is not None:
        rel_meshdir = compiler.get('meshdir', '')
        if rel_meshdir and not os.path.isabs(rel_meshdir):
            abs_meshdir = os.path.normpath(
                os.path.join(os.path.dirname(g1_xml_path), rel_meshdir)
            )
            compiler.set('meshdir', abs_meshdir)

    # --- Inject top-level default classes outside g1 so childclass="g1" can't override them ---
    root_default = root.find('default')
    if root_default is not None:
        scene_vis_cls = ET.SubElement(root_default, 'default')
        scene_vis_cls.set('class', 'scene_vis')
        ET.SubElement(scene_vis_cls, 'geom',
                      group='2', contype='0', conaffinity='0', density='0')
        # scene_col has contype=1/conaffinity=1 baked in — no explicit overrides on the geom
        # that could trigger MuJoCo's collision-class re-match
        scene_col_cls = ET.SubElement(root_default, 'default')
        scene_col_cls.set('class', 'scene_col')
        ET.SubElement(scene_col_cls, 'geom',
                      group='2', contype='1', conaffinity='1', density='0',
                      friction='0.8 0.8 0.01', rgba='0.3 0.8 0.3 0.3')

    # --- Bump contact/constraint limits for dense scene geometry ---
    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    size_el = root.find('size')
    if size_el is None:
        size_el = ET.SubElement(root, 'size')
    size_el.set('nconmax', '400')
    size_el.set('njmax', '4000')

    # --- Disable floor geom (collision + rendering) and remove floor <pair> entries ---
    for geom in root.iter('geom'):
        if geom.get('name') == 'floor':
            geom.set('contype', '0')
            geom.set('conaffinity', '0')
            geom.set('rgba', '0 0 0 0')  # fully transparent — scene mesh replaces it

    for contact_el in root.iter('contact'):
        pairs_to_remove = [
            p for p in contact_el.findall('pair')
            if p.get('geom2') == 'floor' or p.get('geom1') == 'floor'
        ]
        for p in pairs_to_remove:
            contact_el.remove(p)

    # --- Enable foot collision geoms via contype/conaffinity ---
    foot_pattern = (
        'left_foot1_collision', 'left_foot2_collision', 'left_foot3_collision',
        'left_foot4_collision', 'left_foot5_collision', 'left_foot6_collision',
        'left_foot7_collision',
        'right_foot1_collision', 'right_foot2_collision', 'right_foot3_collision',
        'right_foot4_collision', 'right_foot5_collision', 'right_foot6_collision',
        'right_foot7_collision',
    )
    for geom in root.iter('geom'):
        if geom.get('name') in foot_pattern:
            geom.set('contype', '1')
            geom.set('conaffinity', '1')

    if enable_pelvis_collision:
        for geom in root.iter('geom'):
            if geom.get('name') == 'pelvis_collision':
                geom.set('contype', '1')
                geom.set('conaffinity', '1')

    # --- Collect scene mesh files ---
    scene_path = os.path.abspath(os.path.expanduser(os.path.expandvars(scene_path)))
    visual_obj = os.path.join(scene_path, 'scene_collision_vhacd.obj')
    collision_parts = sorted(glob.glob(os.path.join(scene_path, 'scene_collision_parts', '*.obj')))

    if not os.path.isfile(visual_obj):
        raise FileNotFoundError(
            f"[launch] Scene visual mesh not found: {visual_obj}\n"
            f"Run build_collision_meshes.py on your scene first."
        )
    if not collision_parts:
        raise FileNotFoundError(
            f"[launch] No collision part meshes found in: {scene_path}/scene_collision_parts/\n"
            f"Run build_collision_meshes.py on your scene first."
        )

    # --- Add scene meshes to the first <asset> block ---
    # g1.xml has two <asset> blocks; robot meshes are in the first one.
    first_asset = root.find('asset')
    if first_asset is None:
        first_asset = ET.SubElement(root, 'asset')

    ET.SubElement(first_asset, 'mesh', name='scene_visual', file=visual_obj)
    for i, part_path in enumerate(collision_parts):
        ET.SubElement(first_asset, 'mesh', name=f'scene_col_{i}', file=part_path)

    # --- Add scene body to the second <worldbody> (the scene/floor one) ---
    # The second worldbody in g1.xml contains only the floor geom.
    worldbodies = root.findall('worldbody')
    if len(worldbodies) >= 2:
        scene_worldbody = worldbodies[1]
    else:
        scene_worldbody = ET.SubElement(root, 'worldbody')

    # quat=(w x y z): 90° around X converts Y-up OBJ export to MuJoCo Z-up
    scene_body = ET.SubElement(scene_worldbody, 'body',
                               name='scene',
                               pos='0 0 -0.08',
                               quat='0.707107 0.707107 0 0')
    # Explicit inertial prevents the zero-mass crash (density=0 on all geoms → body mass=0)
    ET.SubElement(scene_body, 'inertial', mass='1', pos='0 0 0', diaginertia='1 1 1')

    # All scene geom attributes come from the class — no explicit contype/conaffinity overrides
    # that could cause MuJoCo to re-match to the collision class (group 3)
    ET.SubElement(scene_body, 'geom',
                  name='scene_visual',
                  **{'class': 'scene_vis'},
                  type='mesh',
                  mesh='scene_visual',
                  rgba='0.8 0.7 0.6 1')

    for i in range(len(collision_parts)):
        ET.SubElement(scene_body, 'geom',
                      name=f'scene_col_{i}',
                      **{'class': 'scene_col'},
                      type='mesh',
                      mesh=f'scene_col_{i}')

    # --- Set pelvis initial orientation to match motion anchor body yaw at start_step ---
    # In training the robot spawns at the motion's frame-0 orientation (including yaw).
    # In inference worldToInit_ rotates the motion by (robot_yaw - motion_yaw), so if the
    # robot starts at 0° yaw the entire trajectory is rotated away from the fixed scene.
    # Spawning the robot at the motion's yaw eliminates that rotation.
    if initial_yaw_rad != 0.0:
        half = initial_yaw_rad / 2.0
        qw, qz = math.cos(half), math.sin(half)
        for body in root.iter('body'):
            if body.get('name') == 'pelvis':
                body.set('quat', f'{qw:.6f} 0 0 {qz:.6f}')
                print(f"[launch] Set pelvis quat for {math.degrees(initial_yaw_rad):.1f} deg yaw")
                break

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ET.indent(tree, space='    ')
    tree.write(output_path, encoding='unicode', xml_declaration=False)
    print(f"[launch] Scene XML written to {output_path}")
    return output_path


def setup_scene_model(context):
    scene_path_value = LaunchConfiguration('scene_path').perform(context)
    enable_pelvis = LaunchConfiguration('enable_pelvis_collision').perform(context).lower() in ('true', '1', 'yes')

    if not scene_path_value:
        # No scene: use default unitree_description model
        return [
            SetLaunchConfiguration('model_package', 'unitree_description'),
            SetLaunchConfiguration('model_file',
                                   '/mjcf/' + LaunchConfiguration('robot_type').perform(context) + '.xml'),
        ]

    robot_type_value = LaunchConfiguration('robot_type').perform(context)
    g1_xml_path = os.path.join(
        get_package_share_directory('unitree_description'),
        'mjcf',
        f'{robot_type_value}.xml'
    )

    pkg_share = get_package_share_directory('motion_tracking_controller')
    output_path = os.path.join(pkg_share, 'mjcf', f'{robot_type_value}_scene.xml')

    # wandb OpaqueFunction runs before this (see LaunchDescription order), so policy_path is set
    policy_path_value = LaunchConfiguration('policy_path').perform(context)
    start_step = int(LaunchConfiguration('start_step').perform(context) or '0')
    initial_yaw_rad = _get_initial_yaw_rad(policy_path_value, start_step) if policy_path_value else 0.0

    _build_scene_xml(g1_xml_path, scene_path_value, output_path,
                     enable_pelvis_collision=enable_pelvis,
                     initial_yaw_rad=initial_yaw_rad)

    return [
        SetLaunchConfiguration('model_package', 'motion_tracking_controller'),
        SetLaunchConfiguration('model_file', f'/mjcf/{robot_type_value}_scene.xml'),
    ]


# --------------------------
# ROS nodes / launch wiring
# --------------------------
def control_spawner(names, inactive=False):
    args = list(names)
    if inactive:
        args.append('--inactive')
    return Node(
        package='controller_manager',
        executable='spawner',
        arguments=args,
        output='screen'
    )


def setup_controllers(context):
    robot_type_value = LaunchConfiguration('robot_type').perform(context)
    policy_path_value = LaunchConfiguration('policy_path').perform(context)
    start_step_value = LaunchConfiguration('start_step').perform(context)
    ext_pos_corr = LaunchConfiguration('ext_pos_corr').perform(context)

    kv_pairs = []
    if policy_path_value:
        abs_path = os.path.abspath(os.path.expanduser(os.path.expandvars(policy_path_value)))
        kv_pairs.append(('walking_controller.policy.path', abs_path))
    if start_step_value:
        kv_pairs.append(('walking_controller.motion.start_step', start_step_value))
    if ext_pos_corr.lower() in ["true", "1", "yes"]:
        kv_pairs.append(('state_estimator.estimation.contact.height_sensor_noise', 1e10))
        kv_pairs.append(('state_estimator.estimation.position.topic', "/mid360"))

    controllers_config_path = f'config/{robot_type_value}/controllers.yaml'
    temp_controllers_config_path = generate_temp_config(
        controllers_config_path,
        'motion_tracking_controller',
        kv_pairs
    )

    set_controllers_yaml = SetLaunchConfiguration(
        name='controllers_yaml',
        value=temp_controllers_config_path
    )

    active_list = ["state_estimator", "walking_controller"]
    inactive_list = ["standby_controller"]

    active_spawner = control_spawner(active_list)
    inactive_spawner = control_spawner(inactive_list, inactive=True)

    return [set_controllers_yaml, active_spawner, inactive_spawner]


def generate_launch_description():
    robot_type = LaunchConfiguration('robot_type')
    urdf_name = PythonExpression(["'g1' if '", robot_type, "' == 'g1' else 'sdk1'"])

    robot_description_command = Command([
        PathJoinSubstitution([FindExecutable(name='xacro')]),
        " ",
        PathJoinSubstitution([
            FindPackageShare("unitree_description"),
            "urdf",
            urdf_name,
            "robot.xacro"
        ]),
        " ", "robot_type:=", robot_type,
        " ", "simulation:=", "mujoco"])
    robot_description = {"robot_description": robot_description_command}

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {
            'publish_frequency': 500.0,
            'use_sim_time': True
        }],
    )

    mujoco_simulator = Node(
        package='mujoco_sim_ros2',
        executable='mujoco_sim',
        parameters=[
            {"model_package": LaunchConfiguration('model_package'),
             "model_file": LaunchConfiguration('model_file'),
             "physics_plugins": ["mujoco_ros2_control::MujocoRos2ControlPlugin"],
             "use_sim_time": True
             },
            robot_description,
            LaunchConfiguration('controllers_yaml'),
        ],
        output='screen')

    wandb = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([ThisLaunchFileDir(), "/wandb.launch.py"]),
        launch_arguments={
            "wandb_path": LaunchConfiguration("wandb_path")
        }.items(),
        condition=IfCondition(
            PythonExpression(["'", LaunchConfiguration('policy_path'), "' == ''"])
        )
    )

    scene_opaque_func = OpaqueFunction(function=setup_scene_model)
    controllers_opaque_func = OpaqueFunction(function=setup_controllers)

    teleop = PathJoinSubstitution([
        FindPackageShare('unitree_bringup'),
        'launch',
        'teleop.launch.py'
    ])

    return LaunchDescription([
        DeclareLaunchArgument('robot_type', default_value='g1'),
        DeclareLaunchArgument(
            'policy_path',
            default_value='',
            description='Absolute or ~-expanded path for walking_controller.policy.path'
        ),
        DeclareLaunchArgument(
            'start_step',
            default_value='0',
            description='Integer start step for walking_controller.motion.start_step'
        ),
        DeclareLaunchArgument(
            'ext_pos_corr',
            default_value='false',
            description='Enable external position correction'
        ),
        DeclareLaunchArgument(
            'scene_path',
            default_value='',
            description='Path to scene directory containing scene_collision_vhacd.obj and scene_collision_parts/'
        ),
        DeclareLaunchArgument(
            'enable_pelvis_collision',
            default_value='false',
            description='Enable pelvis_collision geom for motions involving torso contact (e.g. sit-stand)'
        ),
        # Internal args set by OpaqueFunction; defaults used when scene_path is empty
        DeclareLaunchArgument('model_package', default_value='unitree_description'),
        DeclareLaunchArgument(
            'model_file',
            default_value=PythonExpression(["'/mjcf/", robot_type, ".xml'"]),
        ),
        wandb,              # downloads ONNX first so policy_path is set for scene_opaque_func
        scene_opaque_func,
        controllers_opaque_func,
        mujoco_simulator,
        node_robot_state_publisher,
        IncludeLaunchDescription(PythonLaunchDescriptionSource(teleop))
    ])
