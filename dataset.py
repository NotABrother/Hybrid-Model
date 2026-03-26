import json
import random
from pathlib import Path
import os


import pygame
from game import WIDTH, HEIGHT, WINDOW_TITLE, WHITE, BLACK, RED, GREEN, FPS, MAP_HALF, GRID_SIZE, MAP_SIZE

PLAYER_RADIUS = 12
SQUARE_SIZE = 80
PLAYER_CORDS = [WIDTH // 2, HEIGHT // 2]
CORDS = [400, 200]

NUM_IMAGES = 5000
OUTPUT_DIR = Path("dataset//train_reg")

# ==========
dataset = {}
x = 0

def Json_scl(n_xy, img_name, x, i ):
    # dataset = {}
    half = (SQUARE_SIZE // 2)-10
    n_x, n_y = n_xy
    n_x /= WIDTH
    n_y /= HEIGHT

    # result = 0 if n_x in range(0, WIDTH) and n_y in range(0, HEIGHT) else 1
    result = 0 if 0 <= i <= 2499 else 1
    dataset[str(img_name)] = (result)
    if result == 1:
        x+=1

    return dataset, x

def Json_reg(n_xy, img_name):
    n_x, n_y = n_xy
    n_x /= WIDTH
    n_y /= HEIGHT

    dataset[str(img_name)] = [n_x, n_y]
    return dataset

def Json_test(p_xy, n_xy, img_name, x):
    p_x, p_y = p_xy
    n_x, n_y = n_xy
    n_x_px, n_y_px = n_x, n_y
    p_x /= WIDTH
    p_y /= HEIGHT
    n_x /= WIDTH
    n_y /= HEIGHT

    dataset[str(img_name)] = [[p_x, p_y], [n_x, n_y], [1, 0]]
    result = 1 if (0 <= n_x_px <= WIDTH and 0 <= n_y_px <= HEIGHT) else 0
    dataset[str(img_name)] = [[p_x, p_y], [n_x, n_y], [result, 0]]
    if result == 1:
        x += 1
 
    return dataset, x


# ==========

def draw_scene(screen, player_coords, square_coords):
    # камера фиксирована на центре карты (0, 0)
    if MAP_SIZE <= WIDTH:
        camera_x = -MAP_HALF - (WIDTH - MAP_SIZE) // 2
    else:
        camera_x = max(-MAP_HALF, min(-WIDTH // 2, MAP_HALF - WIDTH))
    if MAP_SIZE <= HEIGHT:
        camera_y = -MAP_HALF - (HEIGHT - MAP_SIZE) // 2
    else:
        camera_y = max(-MAP_HALF, min(-HEIGHT // 2, MAP_HALF - HEIGHT))

    for x in range(-MAP_HALF, MAP_HALF + 1, GRID_SIZE):
        screen_x = x - camera_x
        pygame.draw.line(
            screen,
            BLACK,
            (screen_x, -MAP_HALF - camera_y),
            (screen_x, MAP_HALF - camera_y),
            1,
        )
    for y in range(-MAP_HALF, MAP_HALF + 1, GRID_SIZE):
        screen_y = y - camera_y
        pygame.draw.line(
            screen,
            BLACK,
            (-MAP_HALF - camera_x, screen_y),
            (MAP_HALF - camera_x, screen_y),
            1,
        )
    pygame.draw.rect(
        screen,
        BLACK,
        (-MAP_HALF - camera_x, -MAP_HALF - camera_y, MAP_SIZE, MAP_SIZE),
        2,
    )

    # игрок (круг)
    pygame.draw.circle(screen, GREEN, (player_coords[0], player_coords[1]), PLAYER_RADIUS)

    # статичный квадрат в экранных пиксельных координатах
    pygame.draw.rect(
        screen,
        RED,
        (
            square_coords[0] - SQUARE_SIZE // 2,
            square_coords[1] - SQUARE_SIZE // 2,
            SQUARE_SIZE,
            SQUARE_SIZE,
        ),
    )

def circle_rect_collide(cx, cy, radius, rx, ry, size):
    half = size // 2
    closest_x = max(rx - half, min(cx, rx + half))
    closest_y = max(ry - half, min(cy, ry + half))
    dx = cx - closest_x
    dy = cy - closest_y
    return (dx * dx + dy * dy) <= (radius * radius)

def main():
    global x, dataset
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(WINDOW_TITLE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(NUM_IMAGES):
        if i == NUM_IMAGES-1:
            flag=True

        screen.fill(WHITE)
        player_coords = [random.randint(0, WIDTH), random.randint(0, HEIGHT)]
        while True:
            # square_coords = [random.randint(-190, 990), random.randint(-170, 990)]
            # if i >= 500:
            #     square_coords = [random.randint(50, 750), random.randint(50, 750)]
            # else:
            #     square_coords = [-50, -50]
            square_coords = [random.randint(50, 750), random.randint(50, 750)]
            # square_coords = [random.randint(-30, 830), random.randint(-30, 830)]
            if not circle_rect_collide(
                player_coords[0], player_coords[1], PLAYER_RADIUS,
                square_coords[0], square_coords[1], SQUARE_SIZE
            ):
                break
        draw_scene(screen, player_coords, square_coords)
        filename = f"shot_{i}.png"
        # dataset, x = Json_scl(square_coords, filename, x, i)
        dataset = Json_reg(square_coords, filename)
        # dataset, x = Json_test(player_coords, square_coords, filename, x)
        pygame.image.save(screen, str(OUTPUT_DIR / filename))

    pygame.quit()




if __name__ == "__main__":
    main()

    print(f"1: {(x/NUM_IMAGES)*100}%")
    with open(os.path.join(OUTPUT_DIR, "format.json"), "w") as f:
        json.dump(dataset, f)    
