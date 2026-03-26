import pygame
import sys
import math
import random
from PIL import Image
from controler import NeuralController

# параметры окна и мира
WINDOW_TITLE = "Top-Down Game"
WIDTH = 800
HEIGHT = 800
MAP_SIZE = 1600
GRID_SIZE = 40
PLAYER_RADIUS = 12
NPC_SIZE = 80
FPS = 60
screen = None
clock = None


# цвета
WHITE = "#e6e6e6"
BLACK = "#000000"
RED = "#ff0000"
GREEN = "#059c00"

# скорости
SPEED_PL = 3
SPEED_EN = 1

# центр карты в мировых координатах (0, 0)
MAP_HALF = MAP_SIZE // 2
player_x = 0
player_y = 0

# параметры NPC (красный квадрат)
npc_x = random.randint(-MAP_HALF + NPC_SIZE // 2, MAP_HALF - NPC_SIZE // 2)
npc_y = random.randint(-MAP_HALF + NPC_SIZE // 2, MAP_HALF - NPC_SIZE // 2)
npc_angle = random.uniform(0, math.tau)
npc_vx = math.cos(npc_angle) * SPEED_EN
npc_vy = math.sin(npc_angle) * SPEED_EN


def reset_game():
    # сброс позиции игрока и случайный респавн NPC
    global player_x, player_y
    global npc_x, npc_y, npc_vx, npc_vy
    player_x = 0
    player_y = 0
    npc_x = random.randint(-MAP_HALF + NPC_SIZE // 2, MAP_HALF - NPC_SIZE // 2)
    npc_y = random.randint(-MAP_HALF + NPC_SIZE // 2, MAP_HALF - NPC_SIZE // 2)
    npc_angle = random.uniform(0, math.tau)
    npc_vx = math.cos(npc_angle) * SPEED_EN
    npc_vy = math.sin(npc_angle) * SPEED_EN


def circle_rect_collide(cx, cy, radius, rx, ry, size):
    # проверка пересечения круга (игрок) и квадрата (NPC)
    half = size // 2
    closest_x = max(rx - half, min(cx, rx + half))
    closest_y = max(ry - half, min(cy, ry + half))
    dx = cx - closest_x
    dy = cy - closest_y
    return (dx * dx + dy * dy) <= (radius * radius)


def _fixed_camera():
    if MAP_SIZE <= WIDTH:
        camera_x = -MAP_HALF - (WIDTH - MAP_SIZE) // 2
    else:
        camera_x = max(-MAP_HALF, min(-WIDTH // 2, MAP_HALF - WIDTH))
    if MAP_SIZE <= HEIGHT:
        camera_y = -MAP_HALF - (HEIGHT - MAP_SIZE) // 2
    else:
        camera_y = max(-MAP_HALF, min(-HEIGHT // 2, MAP_HALF - HEIGHT))
    return camera_x, camera_y


def _draw_scene(surface, camera_x, camera_y):
    surface.fill(WHITE)
    # сетка и границы карты
    for x in range(-MAP_HALF, MAP_HALF + 1, GRID_SIZE):
        screen_x = x - camera_x
        pygame.draw.line(
            surface,
            BLACK,
            (screen_x, -MAP_HALF - camera_y),
            (screen_x, MAP_HALF - camera_y),
            1,
        )
    for y in range(-MAP_HALF, MAP_HALF + 1, GRID_SIZE):
        screen_y = y - camera_y
        pygame.draw.line(
            surface,
            BLACK,
            (-MAP_HALF - camera_x, screen_y),
            (MAP_HALF - camera_x, screen_y),
            1,
        )
    pygame.draw.rect(
        surface,
        BLACK,
        (-MAP_HALF - camera_x, -MAP_HALF - camera_y, MAP_SIZE, MAP_SIZE),
        2,
    )
    # игрок и NPC
    pygame.draw.circle(
        surface, GREEN, (player_x - camera_x, player_y - camera_y), PLAYER_RADIUS
    )
    pygame.draw.rect(
        surface,
        RED,
        (
            npc_x - NPC_SIZE // 2 - camera_x,
            npc_y - NPC_SIZE // 2 - camera_y,
            NPC_SIZE,
            NPC_SIZE,
        ),
    )


def main():
    global screen, clock
    global player_x, player_y, npc_x, npc_y, npc_vx, npc_vy

    # инициализация окна
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(WINDOW_TITLE)
    clock = pygame.time.Clock()
    reset_game()
    current_camera = {"x": 0.0, "y": 0.0}

    def get_photo():
        frame = pygame.surfarray.array3d(screen)
        frame = frame.swapaxes(0, 1)
        return Image.fromarray(frame)

    def move_circle(coords):
        global player_x, player_y
        if not coords:
            return
        target_x = coords[0] + current_camera["x"]
        target_y = coords[1] + current_camera["y"]
        dx = target_x - player_x
        dy = target_y - player_y
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        step = SPEED_PL
        player_x += step * dx / dist
        player_y += step * dy / dist

    controller = NeuralController(get_photo=get_photo, move_circle=move_circle, interval=0.3)

    # автопилот: движение с отражением от границ
    left_bound = -MAP_HALF + PLAYER_RADIUS
    right_bound = MAP_HALF - PLAYER_RADIUS
    top_bound = -MAP_HALF + PLAYER_RADIUS
    bottom_bound = MAP_HALF - PLAYER_RADIUS
    auto_angle = random.uniform(0.0, math.tau)
    auto_vx = math.cos(auto_angle) * SPEED_PL
    auto_vy = math.sin(auto_angle) * SPEED_PL

    def _rotate_vector(vx, vy, deg):
        rad = math.radians(deg)
        c = math.cos(rad)
        s = math.sin(rad)
        return vx * c - vy * s, vx * s + vy * c

    def scan_step():
        global player_x, player_y
        nonlocal auto_vx, auto_vy
        next_x = player_x + auto_vx
        next_y = player_y + auto_vy

        hit_x = next_x < left_bound or next_x > right_bound
        hit_y = next_y < top_bound or next_y > bottom_bound

        if hit_x:
            auto_vx = -auto_vx
        if hit_y:
            auto_vy = -auto_vy

        if hit_x or hit_y:
            # случайный разворот 70-120 градусов
            delta = random.uniform(70.0, 120.0)
            if random.random() < 0.5:
                delta = -delta
            auto_vx, auto_vy = _rotate_vector(auto_vx, auto_vy, delta)
            # нормализуем скорость
            speed = math.hypot(auto_vx, auto_vy) or 1.0
            auto_vx = auto_vx / speed * SPEED_PL
            auto_vy = auto_vy / speed * SPEED_PL

        player_x = max(left_bound, min(player_x + auto_vx, right_bound))
        player_y = max(top_bound, min(player_y + auto_vy, bottom_bound))

    last_cls = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # движение NPC с отражением/сменой направления на краях
        npc_x += npc_vx
        npc_y += npc_vy
        npc_left = -MAP_HALF + NPC_SIZE // 2
        npc_right = MAP_HALF - NPC_SIZE // 2
        npc_top = -MAP_HALF + NPC_SIZE // 2
        npc_bottom = MAP_HALF - NPC_SIZE // 2
        if npc_x < npc_left or npc_x > npc_right:
            npc_x = max(npc_left, min(npc_x, npc_right))
            npc_angle = random.uniform(0, math.tau)
            npc_vx = math.cos(npc_angle) * SPEED_EN
            npc_vy = math.sin(npc_angle) * SPEED_EN
        if npc_y < npc_top or npc_y > npc_bottom:
            npc_y = max(npc_top, min(npc_y, npc_bottom))
            npc_angle = random.uniform(0, math.tau)
            npc_vx = math.cos(npc_angle) * SPEED_EN
            npc_vy = math.sin(npc_angle) * SPEED_EN

        # столкновение игрока с NPC -> перезапуск
        if circle_rect_collide(player_x, player_y, PLAYER_RADIUS, npc_x, npc_y, NPC_SIZE):
            reset_game()

        # камера следует за игроком, но не выходит за границы карты
        if MAP_SIZE <= WIDTH:
            camera_x = -MAP_HALF - (WIDTH - MAP_SIZE) // 2
        else:
            camera_x = max(-MAP_HALF, min(player_x - WIDTH // 2, MAP_HALF - WIDTH))
        if MAP_SIZE <= HEIGHT:
            camera_y = -MAP_HALF - (HEIGHT - MAP_SIZE) // 2
        else:
            camera_y = max(-MAP_HALF, min(player_y - HEIGHT // 2, MAP_HALF - HEIGHT))

        _draw_scene(screen, camera_x, camera_y)
        pygame.display.flip()
        current_camera["x"] = camera_x
        current_camera["y"] = camera_y

        result_cls, target_coords, cube_score = controller.step()
        if cube_score is not None:
            last_cls = result_cls
            if result_cls == 1:
                if target_coords:
                    print(f"обнаружение: score={cube_score:.3f} coords={target_coords}")
                else:
                    print(f"обнаружение: score={cube_score:.3f} coords=None")
            elif result_cls == 0:
                print(f"нет обнаружения: score={cube_score:.3f}")

        if target_coords is None:
            scan_step()

        # ограничение игрока границами карты
        left_bound = -MAP_HALF + PLAYER_RADIUS
        right_bound = MAP_HALF - PLAYER_RADIUS
        top_bound = -MAP_HALF + PLAYER_RADIUS
        bottom_bound = MAP_HALF - PLAYER_RADIUS
        if player_x < left_bound:
            player_x = left_bound
        if player_x > right_bound:
            player_x = right_bound
        if player_y < top_bound:
            player_y = top_bound
        if player_y > bottom_bound:
            player_y = bottom_bound

        if circle_rect_collide(player_x, player_y, PLAYER_RADIUS, npc_x, npc_y, NPC_SIZE):
            reset_game()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
