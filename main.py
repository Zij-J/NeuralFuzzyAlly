import pyray as pr

# Initialize window
win_dims = pr.Vector2(1200, 400)

pr.init_window(int(win_dims.x), int(win_dims.y), "Minimal Raylib Demo")
pr.set_target_fps(60)

# Global properties
default_char_size = pr.Vector2(50, 50)
input_acceler = pr.Vector2(15000.0, .0) # pixels per second squared
floor_friction = 10000.0                      # pixels per second squared

class Character:
    def __init__(self, pos, color, size=None):
        # Character properties
        self.pos = pos
        self.color = color
        self.velocity = pr.Vector2(.0, .0)
        self.acceler = pr.Vector2(.0, .0)
        self.size = size if size is not None else default_char_size
        self.max_speed = 1000.0
    
    def update(self, dt):
        
        # Friction (at most stop current motion)
        if abs(self.velocity.x) > floor_friction * dt:
            if self.velocity.x > 0:
                self.velocity.x -= floor_friction * dt
            else:
                self.velocity.x += floor_friction * dt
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
        elif self.pos.x > win_dims.x - self.size.x:
            self.pos.x = win_dims.x - self.size.x
            self.velocity.x = .0
        # Vertical boundaries
        if self.pos.y < 0:
            self.pos.y = 0
            self.velocity.y = .0
        elif self.pos.y > win_dims.y - self.size.y:
            self.pos.y = win_dims.y - self.size.y
            self.velocity.y = .0

    def draw(self):
        # a simple square
        pr.draw_rectangle(int(self.pos.x), int(self.pos.y), int(self.size.x), int(self.size.y), self.color)


player = Character(pr.Vector2(win_dims.x // 4 - default_char_size.x // 2, win_dims.y // 2 - default_char_size.y // 2), pr.RED)
ally = Character(pr.Vector2(win_dims.x // 4 * 3 - default_char_size.x // 2, win_dims.y // 2 - default_char_size.y // 2), pr.BLUE)

# Game loop
while not pr.window_should_close():
    dt = pr.get_frame_time()

    # Input handling (accelerate over time)
    player.acceler = pr.Vector2(.0, .0)
    if pr.is_key_down(pr.KeyboardKey.KEY_A):
        player.acceler = pr.vector2_scale(input_acceler, -1)
    if pr.is_key_down(pr.KeyboardKey.KEY_D):
        player.acceler = input_acceler

    player.update(dt)
    ally.update(dt)

    # Drawing
    pr.begin_drawing()
    pr.clear_background(pr.WHITE)
    
    player.draw()
    ally.draw()
    
    pr.end_drawing()

# Cleanup
pr.close_window()
