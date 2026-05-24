import pyray as pr
import fuzzy_ai as ai

# Initialize window
WIN_DIMS = pr.Vector2(1200, 650)
GAME_HEIGHT = 400

pr.init_window(int(WIN_DIMS.x), int(WIN_DIMS.y), "Neural Fuzzy RPG")
pr.set_target_fps(60)

# Global properties
DEFAULT_CHAR_SIZE = pr.Vector2(50, 50)
INPUT_ACCELER = pr.Vector2(15000.0, .0) # pixels per second squared
FLOOR_FRICTION = 10000.0                      # pixels per second squared

# flag
is_ai_learning = False

class Character:
    def __init__(self, pos, color, size=None):
        # Character properties
        self.pos = pos
        self.color = color
        self.velocity = pr.Vector2(.0, .0)
        self.acceler = pr.Vector2(.0, .0)
        self.size = size if size is not None else DEFAULT_CHAR_SIZE
        self.max_speed = 1000.0
    
    def update(self, dt):
        
        # Friction (at most stop current motion)
        if abs(self.velocity.x) > FLOOR_FRICTION * dt:
            if self.velocity.x > 0:
                self.velocity.x -= FLOOR_FRICTION * dt
            else:
                self.velocity.x += FLOOR_FRICTION * dt
        else:
            self.velocity.x = 0.0

        # Update velocity (new motion)
        self.velocity = pr.vector2_add(self.velocity, pr.vector2_scale(self.acceler, dt))

        # Cap maximum speed
        if pr.vector2_length(self.velocity) > self.max_speed:
            self.velocity = pr.vector2_scale(pr.vector2_normalize(self.velocity), self.max_speed)

        # Update position
        self.pos = pr.vector2_add(self.pos, pr.vector2_scale(self.velocity, dt))

        # Horzontial boundaries
        if self.pos.x < 0: 
            self.pos.x = 0
            self.velocity.x = .0
        elif self.pos.x > WIN_DIMS.x - self.size.x:
            self.pos.x = WIN_DIMS.x - self.size.x
            self.velocity.x = .0
        # Vertical boundaries
        if self.pos.y < 0:
            self.pos.y = 0
            self.velocity.y = .0
        elif self.pos.y > GAME_HEIGHT - self.size.y:
            self.pos.y = GAME_HEIGHT - self.size.y
            self.velocity.y = .0

    def draw(self):
        # a simple square
        pr.draw_rectangle(int(self.pos.x), int(self.pos.y), int(self.size.x), int(self.size.y), self.color)


# UI Helpers for fuzzy membership functions visualization
def draw_status_panel(x, y, w, h, distance, speed):
    # Background card
    pr.draw_rectangle(x, y, w, h, pr.Color(20, 22, 27, 255))
    pr.draw_rectangle_lines(x, y, w, h, pr.Color(55, 65, 80, 255))
    
    pr.draw_text("Membership Values", x + 25, y + 20, 22, pr.Color(130, 180, 255, 255))
    
    # Distance and Speed values
    dist_label = "Distance: "
    dist_val = f"{distance:.2f}"
    speed_label = "R. Speed: "
    speed_val = f"{speed:.2f}"
    
    dist_label_w = pr.measure_text(dist_label, 20)
    speed_label_w = pr.measure_text(speed_label, 20)
    
    # Use fixed positioning relative to w to keep the text stable
    speed_label_x = x + w - 220
    speed_val_x = speed_label_x + speed_label_w
    
    dist_label_x = x + w - 460
    dist_val_x = dist_label_x + dist_label_w
    
    pr.draw_text(dist_label, dist_label_x, y + 25, 20, pr.LIGHTGRAY)
    pr.draw_text(dist_val, dist_val_x, y + 25, 20, pr.Color(130, 180, 255, 255))
    pr.draw_text(speed_label, speed_label_x, y + 25, 20, pr.LIGHTGRAY)
    pr.draw_text(speed_val, speed_val_x, y + 25, 20, pr.Color(130, 180, 255, 255))
    
    # Get current values
    near = ai.distance_is_near(distance)
    medium = ai.distance_is_medium(distance)
    far = ai.distance_is_far(distance)
    approach = ai.relat_speed_is_approach(speed)
    depart = ai.relat_speed_is_depart(speed)
    
    indicators = [
        ("Near (Dist)", near, pr.Color(255, 80, 80, 255)),
        ("Medium (Dist)", medium, pr.Color(255, 130, 50, 255)),
        ("Far (Dist)", far, pr.Color(80, 180, 255, 255)),
        ("Approach (Speed)", approach, pr.Color(180, 100, 255, 255)),
        ("Depart (Speed)", depart, pr.Color(255, 220, 80, 255))
    ]
    
    row_y = y + 70
    row_h = 32
    for label, val, base_color in indicators:
        # Draw Label
        pr.draw_text(label, x + 25, row_y + 4, 18, pr.LIGHTGRAY)
        
        # Draw progress bar background
        bar_x = x + 180
        bar_w = w - 350
        bar_h = 18
        pr.draw_rectangle(bar_x, row_y + 4, bar_w, bar_h, pr.Color(32, 35, 42, 255))
        
        # Draw progress bar fill (using alpha proportional to value)
        fill_w = int(val * bar_w)
        if fill_w > 0:
            fill_color = pr.Color(base_color.r, base_color.g, base_color.b, int(40 + val * 215))
            pr.draw_rectangle(bar_x, row_y + 4, fill_w, bar_h, fill_color)
            pr.draw_line(bar_x + fill_w, row_y + 4, bar_x + fill_w, row_y + 4 + bar_h, base_color)
            
        pr.draw_rectangle_lines(bar_x, row_y + 4, bar_w, bar_h, pr.Color(55, 65, 80, 255))
        
        # Draw value string
        pr.draw_text(f"{val:.2f}", bar_x + bar_w + 15, row_y + 4, 18, pr.LIGHTGRAY)
        
        # Color Box (Glow light)
        box_x = x + w - 50
        box_size = 18
        glow_color = pr.Color(base_color.r, base_color.g, base_color.b, int(15 + val * 240))
        pr.draw_rectangle(box_x, row_y + 4, box_size, box_size, glow_color)
        border_glow = pr.Color(base_color.r, base_color.g, base_color.b, int(60 + val * 195))
        pr.draw_rectangle_lines(box_x, row_y + 4, box_size, box_size, border_glow)
        
        row_y += row_h

player = Character(pr.Vector2(WIN_DIMS.x // 4 - DEFAULT_CHAR_SIZE.x // 2, GAME_HEIGHT // 2 - DEFAULT_CHAR_SIZE.y // 2), pr.RED)
ally = Character(pr.Vector2(WIN_DIMS.x // 4 * 3 - DEFAULT_CHAR_SIZE.x // 2, GAME_HEIGHT // 2 - DEFAULT_CHAR_SIZE.y // 2), pr.BLUE)

# Game loop
while not pr.window_should_close():
    dt = pr.get_frame_time()

    # Input handling (accelerate over time)
    player.acceler = pr.Vector2(.0, .0)
    if pr.is_key_down(pr.KeyboardKey.KEY_A):
        player.acceler = pr.vector2_scale(INPUT_ACCELER, -1)
    if pr.is_key_down(pr.KeyboardKey.KEY_D):
        player.acceler = INPUT_ACCELER

    # Calculate distance and relative speed for AI
    direction = 1.0 
    if ally.pos.x < player.pos.x:
        direction = -1.0
    distance = pr.vector2_length(pr.vector2_subtract(player.pos, ally.pos))
    raw_relative_speed = direction * (ally.velocity.x - player.velocity.x)

    # AI Learning
    if is_ai_learning:
        ai.learn_coeffs(distance, raw_relative_speed, direction * ally.acceler.x)

    # AI control (follow player)
    else:
        raw_acceler = ai.follow_acceler_raw_x(distance, raw_relative_speed)
        ally.acceler = pr.Vector2(direction * raw_acceler, 0.0)

    player.update(dt)
    ally.update(dt)

    # Drawing
    pr.begin_drawing()
    pr.clear_background(pr.Color(240, 242, 245, 255))
    
    # Draw game arena background
    pr.draw_rectangle(0, 0, int(WIN_DIMS.x), GAME_HEIGHT, pr.Color(235, 237, 240, 255))
    
    player.draw()
    ally.draw()
    
    # Dashboard section background
    draw_status_panel(0, GAME_HEIGHT, int(WIN_DIMS.x), int(WIN_DIMS.y - GAME_HEIGHT), distance, raw_relative_speed)
    
    pr.end_drawing()

# Cleanup
pr.close_window()
