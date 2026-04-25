import numpy as np

from ..ui.ui_utils import Colors
from .navdreamer_navigator import NavDreamerNavigator


class NavigationHandler:
    """导航流程调度器，负责在新旧导航链路之间切换。"""
    def __init__(self, planner, llm_interface=None, navdreamer_config=None):
        """初始化导航处理器，并按配置挂载 NavDreamer 高层流程。"""
        self.planner = planner
        self.navdreamer = None

        detector = getattr(self.planner, "visual_detector", None)
        cfg = navdreamer_config or {}
        if llm_interface is not None and detector is not None and cfg.get("enabled", True):
            self.navdreamer = NavDreamerNavigator(
                planner=self.planner,
                llm_interface=llm_interface,
                visual_detector=detector,
                config=cfg,
            )

    def navigate_to_target(self, user_command: str) -> bool:
        """视觉导航统一入口：优先 NavDreamer，失败时回退旧流程。"""
        print(f"{Colors.YELLOW}Navigating with EgoPlanner...{Colors.RESET}")

        if self.navdreamer is not None:
            nav_ok, nav_reason = self.navdreamer.navigate(user_command)
            if nav_ok:
                print(f"{Colors.GREEN}NavDreamer navigation complete{Colors.RESET}")
                return True
            if bool(getattr(self.navdreamer, "precomputed_raw_enabled", False)) and bool(
                getattr(self.navdreamer, "precomputed_disable_fallback", True)
            ):
                print(
                    f"{Colors.YELLOW}NavDreamer failed ({nav_reason}), precomputed mode fallback disabled{Colors.RESET}"
                )
                return False
            if bool(getattr(self.navdreamer, "remote_server_enabled", False)) and bool(
                getattr(self.navdreamer, "remote_server_disable_fallback", True)
            ):
                print(
                    f"{Colors.YELLOW}NavDreamer failed ({nav_reason}), remote-server mode fallback disabled{Colors.RESET}"
                )
                return False
            print(
                f"{Colors.YELLOW}NavDreamer failed ({nav_reason}), fallback to direct target navigation{Colors.RESET}"
            )

        return self._navigate_direct(user_command)

    def _navigate_direct(self, user_command: str) -> bool:
        """旧版直达目标流程：检测目标后直接发送单目标给规划器。"""
        try:
            client = self.planner.client
            detector = self.planner.visual_detector

            if not detector:
                print(f"{Colors.RED}Visual detector not enabled{Colors.RESET}")
                return False

            print(f"{Colors.CYAN}[DEBUG] Starting visual target detection for command: {user_command}{Colors.RESET}")
            success, target_position = detector.detect_visual_target(client, user_command, search_360=True)
            print(f"{Colors.CYAN}[DEBUG] Detection success: {success}, target_position: {target_position}{Colors.RESET}")

            if success and target_position != (0, 0, 0):
                print(
                    f"{Colors.GREEN}Target position: X={target_position[0]:.2f}, "
                    f"Y={target_position[1]:.2f}, Z={target_position[2]:.2f}{Colors.RESET}"
                )

                target = np.array([target_position[0], target_position[1], target_position[2]], dtype=float)
                current = self.planner.get_drone_pose()["position"]
                direction = target - current
                distance = np.linalg.norm(direction)
                standoff = float(getattr(self.planner, "target_standoff_distance", 2.5))

                if distance > standoff and distance > 1e-6:
                    goal_position = target - (direction / distance) * standoff
                else:
                    goal_position = current.copy()
                    print(f"{Colors.YELLOW}Target is already within standoff distance, hovering in place{Colors.RESET}")

                self.planner.set_debug_targets(target, goal_position)

                print(f"{Colors.YELLOW}Starting path planning and navigation...{Colors.RESET}")
                self.planner.take_control()
                self.planner.plan_to_position(goal_position)

                nav_ok, nav_reason = self.planner.wait_for_completion()
                if nav_ok:
                    print(f"{Colors.GREEN}Navigation complete{Colors.RESET}")
                    return True

                print(f"{Colors.RED}Target not reached ({nav_reason}){Colors.RESET}")
                return False

            print(f"{Colors.RED}Failed to get valid target position{Colors.RESET}")
            return False

        except Exception as e:
            print(f"{Colors.RED}Navigation error: {str(e)}{Colors.RESET}")
            import traceback

            traceback.print_exc()
            return False
