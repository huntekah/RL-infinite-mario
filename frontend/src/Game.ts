import Phaser from 'phaser';

const TILE_SIZE = 32;
const VIEWPORT_WIDTH = 800;
const VIEWPORT_HEIGHT = 600;
const TILES_PER_CHUNK = 40;

const TILE_EMPTY = 0;
const TILE_GROUND = 1;
const TILE_BLOCK = 2;
const TILE_QUESTION = 3;
const TILE_PIPE_LEFT = 4;
const TILE_PIPE_MIDDLE = 5;
const TILE_PIPE_RIGHT = 6;
const TILE_GOOMBA = 7;
const TILE_BULLET = 8;
const TILE_COIN = 9;
const TILE_QUESTION_USED = 10;
const TILE_QUESTION_MULTI = 11;
const TILE_QUESTION_POWER = 12;
const TILE_HIDDEN_BLOCK = 18;
const TILE_HIDDEN_COIN = 19;
const TILE_BRICK_COIN = 20;
const TILE_BRICK_1UP = 21;
const TILE_KOOPA = 22;
const TILE_FLAGPOLE = 24;

const TILE_COLORS: Record<number, number> = {
    0: 0x000000,
    1: 0x8B4513,
    2: 0xCD853F,
    3: 0xFFD700,
    4: 0x228B3A,
    5: 0x006400,
    6: 0x228B3A,
    7: 0xA52A2A,
    8: 0x4B0082,
    9: 0xFFD700,
    10: 0x9c5a1e,
    11: 0xffc000,
    12: 0xffa040,
    18: 0x506040,
    19: 0x5a7048,
    20: 0xb46428,
    21: 0xb46428,
    22: 0x00b418,
    24: 0xd2b41e,
};

// Physics constants kept ONLY for enemy/powerup rendering and fireball visuals.
// Mario physics are now computed server-side.
const GRAVITY = 1200;
const GOOMBA_SPEED = 45;
const SHELL_SPEED = 300;

// Consecutive stomp combo scores: 100, 200, 400, 800, 1000, then 1-UP
const COMBO_SCORES = [100, 200, 400, 800, 1000];

// Jump velocity kept for stomp-bounce and death animations only
const JUMP_VELOCITY = -Math.sqrt(2 * GRAVITY * TILE_SIZE * 2.2);

/** Format training step count for display (e.g. 12500 -> "12.5k", 1000 -> "1k"). */
function formatStepCount(step: number): string {
    if (step >= 1000) {
        const k = step / 1000;
        return k % 1 === 0 ? `${k}k` : `${k.toFixed(1)}k`;
    }
    return String(step);
}

type MarioForm = 'small' | 'super' | 'fire';
type PowerupType = 'mushroom' | 'flower' | 'starman' | '1up';
type EnemyState = 'walk' | 'squashed' | 'dead' | 'shell_idle' | 'shell_moving';

export interface ChunkData {
    chunk_id: number;
    width: number;
    height: number;
    tiles: number[][];
    brick_1up_cells?: [number, number][];  // [row, col] in chunk-local coords
    piranha_pipes?: [number, number][];    // [row, col] pipe top-center for Piranha
}

interface StatePayload {
    type: 'state';
    payload: {
        session_id: string;
        mario_x: number;
        mario_y: number;
        mode: string;
        coins_collected: number;
        score: number;
        is_dead: boolean;
        elapsed_ms: number;
        max_distance: number;
        action_taken: number[];
        mario_vx: number;
        mario_vy: number;
        on_ground: boolean;
        mario_form: MarioForm;
        map_seed: number;
        steps_per_frame: number;
        stomp_this_frame?: boolean;
        powerup_this_frame?: boolean;
        powerup_type?: 'mushroom' | 'flower' | 'starman' | '1up';
        cleared_cells?: [number, number][];
        brick_break_this_frame?: boolean;
        damage_taken_this_frame?: boolean;
    };
}

export class Application extends Phaser.Scene {
    private ws: WebSocket | null = null;
    private chunks: Map<number, ChunkData> = new Map();
    private loadingChunks: Set<number> = new Set();

    private solidGroup!: Phaser.Physics.Arcade.StaticGroup;
    private coinGroup!: Phaser.Physics.Arcade.StaticGroup;
    private enemyGroup!: Phaser.Physics.Arcade.Group;
    private powerupGroup!: Phaser.Physics.Arcade.Group;
    private fireballGroup!: Phaser.Physics.Arcade.Group;
    private mario!: Phaser.Physics.Arcade.Sprite;

    private cursorKeys!: Phaser.Types.Input.Keyboard.CursorKeys;
    private keyW!: Phaser.Input.Keyboard.Key;
    private keyA!: Phaser.Input.Keyboard.Key;
    private keyD!: Phaser.Input.Keyboard.Key;
    private keyShift!: Phaser.Input.Keyboard.Key;
    private keyJ!: Phaser.Input.Keyboard.Key;
    private keyX!: Phaser.Input.Keyboard.Key;
    private keyS!: Phaser.Input.Keyboard.Key;
    private keyEnter!: Phaser.Input.Keyboard.Key;

    private currentChunkId = 0;
    private score = 0;
    private coinsCollected = 0;
    private lives = 3;
    private timer = 400;
    private gameOver = false;
    private distanceTraveled = 0;
    private maxDistanceReached = 0;
    private autoMode = false;
    private isDead = false;
    private stompThisFrame = false;
    private powerupThisFrame = false;
    private powerupTypeThisFrame: 'mushroom' | 'flower' | 'starman' | '1up' | undefined = undefined;
    private brickBreakThisFrame = false;
    private clearedCells: [number, number][] = [];
    private collectedCoinCells: Set<string> = new Set();
    private startTime = 0;
    private sessionId = `session_${Date.now()}`;
    private mapSeed = Math.floor(Math.random() * 1_000_000_000);
    private currentAction: number[] = [0, 0, 0, 0, 0];
    private gameSpeed = 1;

    private marioForm: MarioForm = 'small';
    private invincibleUntil = 0;
    private starUntil = 0;
    private serverInvincible = false;
    private serverStar = false;
    private damageTakenThisFrame = false;

    private prevFirePressed = false;
    private fireCooldownUntil = 0;
    private autoAction = { left: false, right: false, jump: false, sprint: false, crouch: false };

    private comboCount = 0;

    // Server-authoritative state received from backend
    private serverX = 100;
    private serverY = 300;
    private serverVx = 0;
    private serverVy = 0;
    private serverOnGround = false;
    private serverSkidding = false;
    private serverCrouching = false;
    private serverSprinting = false;

    // Throttle physics ticks to match backend DT (1/30 s)
    private lastPhysSendTime = 0;
    private readonly PHYS_INTERVAL_MS = 1000 / 30;
    /** When true, we sent "reset" and must not send "state" until we get a response (ensures backend clears session/dreamer before next state). */
    private waitingForResetAck = false;

    private questionBlocks: Phaser.Physics.Arcade.Sprite[] = [];
    private brickBlocks: Phaser.Physics.Arcade.Sprite[] = [];
    private solidByCell: Map<string, Phaser.Physics.Arcade.Sprite> = new Map();

    private viewGridContainer!: Phaser.GameObjects.Container;
    private viewGridTiles: Phaser.GameObjects.Rectangle[] = [];
    private chunkLoadFailures = 0;

    constructor() {
        super({ key: 'Game' });
    }

    preload(): void {
        this.createTextures();
    }

    create(): void {
        this.physics.world.gravity.y = GRAVITY;
        this.cameras.main.setBackgroundColor(0x6B8CFF);
        this.createBackground();

        this.solidGroup = this.physics.add.staticGroup();
        this.coinGroup = this.physics.add.staticGroup();
        this.enemyGroup = this.physics.add.group({ allowGravity: true });
        this.powerupGroup = this.physics.add.group({ allowGravity: true });
        this.fireballGroup = this.physics.add.group({ allowGravity: true });

        this.mario = this.physics.add.sprite(100, 300, 'mario');
        this.mario.setCollideWorldBounds(false);
        this.mario.setDepth(10);
        this.applyMarioForm('small');

        // Mario physics are server-authoritative: disable Phaser physics on Mario.
        const marioBody = this.mario.body as Phaser.Physics.Arcade.Body;
        marioBody.allowGravity = false;
        marioBody.moves = false;

        // Mario no longer collides with solids locally — the backend resolves this.
        // Keep colliders for enemies, powerups, coins, fireballs vs solids.
        this.physics.add.overlap(this.mario, this.coinGroup, this.collectCoin, undefined, this);
        this.physics.add.overlap(this.mario, this.enemyGroup, this.hitEnemy, undefined, this);
        this.physics.add.overlap(this.mario, this.powerupGroup, this.collectPowerup, undefined, this);
        this.physics.add.collider(this.enemyGroup, this.solidGroup, this.onEnemySolidCollision, this.solidProcessCb, this);
        this.physics.add.collider(this.enemyGroup, this.enemyGroup, this.onEnemyEnemyCollision, undefined, this);
        this.physics.add.collider(this.powerupGroup, this.solidGroup, this.onPowerupSolidCollision, undefined, this);
        this.physics.add.collider(this.fireballGroup, this.solidGroup, this.onFireballSolidCollision, undefined, this);
        this.physics.add.overlap(this.fireballGroup, this.enemyGroup, this.onFireballHitEnemy, undefined, this);

        this.cursorKeys = this.input.keyboard!.createCursorKeys();
        this.keyW = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.W);
        this.keyA = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.A);
        this.keyD = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.D);
        this.keyShift = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.SHIFT);
        this.keyJ = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.J);
        this.keyX = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.X);
        this.keyS = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.S);
        this.keyEnter = this.input.keyboard!.addKey(Phaser.Input.Keyboard.KeyCodes.ENTER);

        this.startTime = Date.now();
        this.loadChunk(0);
        this.loadChunk(1);
        this.loadChunk(2);
        this.setMapStatus(`Map status: loading chunks (seed ${this.mapSeed})...`);
        this.createViewGrid();
        this.connectWebSocket();
        console.log(`Game started with session ID: ${this.sessionId}`);
    }

    private createBackground(): void {
        const worldWidth = TILES_PER_CHUNK * TILE_SIZE * 50;

        for (let x = 0; x < worldWidth; x += 600) {
            const hill = this.add.image(x + 64, 15 * TILE_SIZE - 24, 'hill');
            hill.setOrigin(0.5, 1);
            hill.setScale(1.5 + Math.sin(x * 0.003) * 0.5);
            hill.setScrollFactor(0.3);
            hill.setDepth(-2);
            hill.setAlpha(0.5);
        }

        const cloudPositions = [
            { x: 100, y: 40 }, { x: 400, y: 60 }, { x: 700, y: 30 },
            { x: 1100, y: 55 }, { x: 1500, y: 35 }, { x: 1900, y: 50 },
            { x: 2400, y: 45 }, { x: 3000, y: 30 }, { x: 3600, y: 60 },
        ];
        for (const pos of cloudPositions) {
            const cloud = this.add.image(pos.x, pos.y, 'cloud');
            cloud.setScrollFactor(0.15);
            cloud.setDepth(-1);
            cloud.setAlpha(0.85);
            cloud.setScale(0.6 + Math.random() * 0.5);
        }
    }

    update(): void {
        if (this.gameOver) {
            if (Phaser.Input.Keyboard.JustDown(this.keyEnter)) {
                this.resetScene();
                return;
            }
            return;
        }
        this.readInputs();
        this.applyServerState();
        if (this.serverOnGround) this.comboCount = 0;
        this.updateEnemies();
        this.updatePowerups();
        this.handleQuestionBlockHits();
        this.handleInvincibilityVisuals();
        this.checkChunkBoundary();
        this.updateObservationGrid();
        this.sendState();
    }

    private createTextures(): void {
        const S = TILE_SIZE;
        const g = this.make.graphics({ x: 0, y: 0 });

        // --- Ground: brown dirt with green grass top ---
        g.fillStyle(0x8B4513, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x6B3410, 1);
        g.fillRect(4, 12, 6, 4); g.fillRect(18, 20, 5, 3); g.fillRect(10, 26, 7, 3);
        g.fillStyle(0x2ECC40, 1);
        g.fillRect(0, 0, S, 5);
        g.fillStyle(0x27AE36, 1);
        g.fillRect(0, 3, S, 2);
        g.fillStyle(0x2ECC40, 1);
        g.fillRect(3, 5, 3, 3); g.fillRect(14, 5, 2, 2); g.fillRect(24, 5, 4, 3);
        g.generateTexture('ground', S, S);

        // --- Brick: classic red/brown brick with mortar ---
        g.clear();
        g.fillStyle(0xC84A31, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x9C3A26, 1);
        g.fillRect(0, 0, S, 1); g.fillRect(0, 15, S, 2); g.fillRect(0, 31, S, 1);
        g.fillRect(7, 0, 2, 15); g.fillRect(23, 0, 2, 15);
        g.fillRect(0, 17, 2, 14); g.fillRect(15, 17, 2, 14);
        g.fillStyle(0xD85A45, 1);
        g.fillRect(1, 1, 5, 1); g.fillRect(10, 1, 5, 1);
        g.fillRect(1, 18, 5, 1); g.fillRect(18, 18, 5, 1);
        g.generateTexture('brick', S, S);

        // --- Question block: gold with "?" ---
        g.clear();
        g.fillStyle(0xE6A817, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0xB8860B, 1);
        g.lineStyle(2, 0xB8860B, 1);
        g.strokeRect(1, 1, S - 2, S - 2);
        g.fillStyle(0x654321, 1);
        g.fillRect(2, 2, 3, 3); g.fillRect(S - 5, 2, 3, 3);
        g.fillRect(2, S - 5, 3, 3); g.fillRect(S - 5, S - 5, 3, 3);
        g.fillStyle(0xFFF8DC, 1);
        g.fillRect(12, 7, 8, 3);
        g.fillRect(17, 10, 3, 4);
        g.fillRect(12, 14, 8, 3);
        g.fillRect(12, 14, 3, 4);
        g.fillRect(14, 21, 4, 3);
        g.fillRect(14, 26, 4, 3);
        g.generateTexture('question', S, S);

        g.clear();
        g.fillStyle(0x9C5A1E, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x7a4417, 1);
        g.fillRect(0, 0, S, 2);
        g.fillRect(0, S - 2, S, 2);
        g.generateTexture('question_used', S, S);

        g.clear();
        g.fillStyle(0xFFB700, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0xFFF0A0, 1);
        g.fillRect(12, 8, 8, 14);
        g.generateTexture('question_multi', S, S);

        g.clear();
        g.fillStyle(0xFF9445, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0xFFF8DC, 1);
        g.fillCircle(S / 2, S / 2, 6);
        g.generateTexture('question_power', S, S);

        // --- Pipe left edge ---
        g.clear();
        g.fillStyle(0x1B8C2E, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x43C760, 1);
        g.fillRect(0, 0, 6, S);
        g.fillStyle(0x0D6B1C, 1);
        g.fillRect(S - 4, 0, 4, S);
        g.fillStyle(0x43C760, 1);
        g.fillRect(2, 0, 3, S);
        g.generateTexture('pipe_left', S, S);

        // --- Pipe middle ---
        g.clear();
        g.fillStyle(0x1B8C2E, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x43C760, 1);
        g.fillRect(6, 0, 8, S);
        g.fillStyle(0x0D6B1C, 1);
        g.fillRect(S - 6, 0, 6, S);
        g.generateTexture('pipe_middle', S, S);

        // --- Pipe right edge ---
        g.clear();
        g.fillStyle(0x1B8C2E, 1);
        g.fillRect(0, 0, S, S);
        g.fillStyle(0x0D6B1C, 1);
        g.fillRect(S - 6, 0, 6, S);
        g.fillStyle(0x43C760, 1);
        g.fillRect(0, 0, 4, S);
        g.generateTexture('pipe_right', S, S);

        // --- Flagpole: green pole with gold ball on top ---
        g.clear();
        g.fillStyle(0x2ECC40, 1);
        g.fillRect(10, 0, 12, S);
        g.fillStyle(0xD4AF37, 1);
        g.fillCircle(S / 2, 4, 8);
        g.fillStyle(0xFFD700, 1);
        g.fillCircle(S / 2, 4, 5);
        g.generateTexture('flagpole', S, S);

        // --- Goomba: brown mushroom with angry eyes ---
        g.clear();
        g.fillStyle(0x965A2C, 1);
        g.fillEllipse(S / 2, S / 2 - 2, 26, 22);
        g.fillStyle(0x7A3B10, 1);
        g.fillEllipse(S / 2, S / 2 - 6, 28, 16);
        g.fillStyle(0xFFFFFF, 1);
        g.fillEllipse(S / 2 - 5, S / 2 - 2, 7, 8);
        g.fillEllipse(S / 2 + 5, S / 2 - 2, 7, 8);
        g.fillStyle(0x000000, 1);
        g.fillCircle(S / 2 - 4, S / 2 - 1, 2);
        g.fillCircle(S / 2 + 6, S / 2 - 1, 2);
        g.lineStyle(2, 0x000000, 1);
        g.lineBetween(S / 2 - 8, S / 2 - 7, S / 2 - 2, S / 2 - 5);
        g.lineBetween(S / 2 + 8, S / 2 - 7, S / 2 + 2, S / 2 - 5);
        g.fillStyle(0x000000, 1);
        g.fillRect(S / 2 - 3, S / 2 + 5, 6, 2);
        g.fillStyle(0x000000, 1);
        g.fillEllipse(S / 2 - 6, S - 4, 10, 6);
        g.fillEllipse(S / 2 + 6, S - 4, 10, 6);
        g.generateTexture('goomba', S, S);

        g.clear();
        g.fillStyle(0x8b5a2c, 1);
        g.fillEllipse(S / 2, S / 2 + 9, 24, 10);
        g.generateTexture('goomba_squash', S, S);

        // --- Bullet Bill: dark cylinder with eyes ---
        g.clear();
        g.fillStyle(0x222222, 1);
        g.fillRect(4, 8, S - 8, S - 16);
        g.fillEllipse(S - 4, S / 2, 10, S - 16);
        g.fillStyle(0x111111, 1);
        g.fillEllipse(6, S / 2, 12, S - 20);
        g.fillStyle(0xFFFFFF, 1);
        g.fillEllipse(S / 2, S / 2, 8, 10);
        g.fillStyle(0x000000, 1);
        g.fillCircle(S / 2 - 1, S / 2, 3);
        g.fillStyle(0x8B0000, 1);
        g.fillRect(S - 10, 6, 4, S - 12);
        g.generateTexture('bill', S, S);

        // --- Koopa: green turtle (walk) ---
        g.clear();
        g.fillStyle(0x00b400, 1);
        g.fillEllipse(S / 2, S / 2 - 2, 24, 20);
        g.fillStyle(0x008000, 1);
        g.fillEllipse(S / 2, S / 2 - 6, 26, 14);
        g.fillStyle(0xFFFFFF, 1);
        g.fillEllipse(S / 2 - 5, S / 2 - 2, 6, 7);
        g.fillEllipse(S / 2 + 5, S / 2 - 2, 6, 7);
        g.fillStyle(0x000000, 1);
        g.fillCircle(S / 2 - 4, S / 2 - 1, 2);
        g.fillCircle(S / 2 + 6, S / 2 - 1, 2);
        g.fillStyle(0x228B22, 1);
        g.fillEllipse(S / 2 - 6, S - 4, 10, 6);
        g.fillEllipse(S / 2 + 6, S - 4, 10, 6);
        g.generateTexture('koopa', S, S);

        // --- Koopa shell (idle and moving) ---
        g.clear();
        g.fillStyle(0x00b400, 1);
        g.fillEllipse(S / 2, S / 2 + 4, 26, 14);
        g.fillStyle(0x008000, 1);
        g.fillRect(4, 10, S - 8, 12);
        g.generateTexture('koopa_shell', S, S);

        // --- Piranha Plant: red-green head with teeth ---
        g.clear();
        g.fillStyle(0xC83030, 1);
        g.fillEllipse(S / 2, S / 2 - 4, 20, 18);
        g.fillStyle(0x2E8B2E, 1);
        g.fillRect(S / 2 - 4, S / 2 + 4, 8, 12);
        g.fillStyle(0xFFFFFF, 1);
        g.fillCircle(S / 2 - 4, S / 2 - 6, 3);
        g.fillCircle(S / 2 + 4, S / 2 - 6, 3);
        g.fillStyle(0x000000, 1);
        g.fillRect(S / 2 - 6, S / 2 + 2, 4, 3);
        g.fillRect(S / 2 + 2, S / 2 + 2, 4, 3);
        g.generateTexture('piranha', S, S);

        // --- Coin: golden circle with shine ---
        g.clear();
        g.fillStyle(0xFFD700, 1);
        g.fillCircle(S / 2, S / 2, 11);
        g.fillStyle(0xFFA500, 1);
        g.fillCircle(S / 2, S / 2, 8);
        g.fillStyle(0xFFD700, 1);
        g.fillCircle(S / 2, S / 2, 6);
        g.fillStyle(0xFFEE88, 1);
        g.fillCircle(S / 2 - 2, S / 2 - 2, 3);
        g.generateTexture('coin', S, S);

        // --- Mario: red cap, face, blue overalls ---
        g.clear();
        g.fillStyle(0xE52521, 1);
        g.fillRect(6, 2, 20, 6);
        g.fillRect(4, 4, 24, 4);
        g.fillStyle(0xE52521, 1);
        g.fillRect(2, 8, 16, 3);
        g.fillStyle(0xFDB974, 1);
        g.fillRect(6, 8, 20, 10);
        g.fillStyle(0x000000, 1);
        g.fillRect(18, 10, 3, 3);
        g.fillStyle(0x5C3A1E, 1);
        g.fillRect(14, 15, 12, 2);
        g.fillStyle(0xE52521, 1);
        g.fillRect(6, 18, 20, 4);
        g.fillStyle(0x3B6CE7, 1);
        g.fillRect(4, 22, 24, 6);
        g.fillStyle(0xFFD700, 1);
        g.fillRect(8, 22, 3, 2); g.fillRect(21, 22, 3, 2);
        g.fillStyle(0x6B3410, 1);
        g.fillRect(4, 28, 10, 4);
        g.fillRect(18, 28, 10, 4);
        g.generateTexture('mario', S, S);

        g.clear();
        g.fillStyle(0xff4040, 1);
        g.fillCircle(S / 2, S / 2 - 3, 11);
        g.fillStyle(0xffffff, 1);
        g.fillRect(10, 10, 12, 8);
        g.fillStyle(0xff4040, 1);
        g.fillRect(14, 12, 4, 6);
        g.generateTexture('mushroom', S, S);

        g.clear();
        g.fillStyle(0xff8f00, 1);
        g.fillRect(8, 8, 16, 18);
        g.fillStyle(0xfff176, 1);
        g.fillCircle(16, 10, 9);
        g.generateTexture('flower', S, S);

        g.clear();
        g.fillStyle(0xffeb3b, 1);
        g.fillPoints([{ x: 16, y: 2 }, { x: 20, y: 11 }, { x: 30, y: 11 }, { x: 22, y: 18 }, { x: 25, y: 30 }, { x: 16, y: 23 }, { x: 7, y: 30 }, { x: 10, y: 18 }, { x: 2, y: 11 }, { x: 12, y: 11 }], true);
        g.generateTexture('starman', S, S);

        g.clear();
        g.fillStyle(0xff6f00, 1);
        g.fillCircle(S / 2, S / 2, 8);
        g.fillStyle(0xffd180, 1);
        g.fillCircle(S / 2 - 2, S / 2 - 2, 3);
        g.generateTexture('fireball', S, S);

        // --- 1-UP mushroom: green ---
        g.clear();
        g.fillStyle(0x00c800, 1);
        g.fillCircle(S / 2, S / 2 - 3, 11);
        g.fillStyle(0xffffff, 1);
        g.fillRect(10, 10, 12, 8);
        g.fillStyle(0x228b22, 1);
        g.fillRect(14, 12, 4, 6);
        g.generateTexture('1up_mushroom', S, S);

        // --- Cloud texture ---
        g.clear();
        g.fillStyle(0xFFFFFF, 0.9);
        g.fillEllipse(40, 28, 40, 24);
        g.fillEllipse(64, 22, 36, 28);
        g.fillEllipse(88, 26, 40, 22);
        g.fillStyle(0xF0F8FF, 0.7);
        g.fillEllipse(56, 18, 30, 18);
        g.generateTexture('cloud', 128, 48);

        // --- Hill texture ---
        g.clear();
        g.fillStyle(0x4CAF50, 0.5);
        g.fillTriangle(0, 64, 64, 0, 128, 64);
        g.fillStyle(0x388E3C, 0.4);
        g.fillTriangle(10, 64, 64, 10, 118, 64);
        g.generateTexture('hill', 128, 64);

        g.destroy();
    }

    private connectWebSocket(): void {
        try {
            const wsUrl = `ws://${window.location.hostname}:8000/ws/game/${this.sessionId}`;
            this.ws = new WebSocket(wsUrl);

            this.ws.onopen = () => {
                console.log('Connected to backend via WebSocket');
                // Tell backend about our map seed so it initialises physics
                this.waitingForResetAck = true;
                this.ws?.send(JSON.stringify({
                    type: 'reset',
                    map_seed: this.mapSeed,
                }));
            };

            this.ws.onclose = (event) => {
                console.log(`Disconnected from backend: ${event.reason}`);
                setTimeout(() => this.connectWebSocket(), 3000);
            };

            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
            };

            this.ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (this.waitingForResetAck) this.waitingForResetAck = false;

                // Auto-mode: backend chose an action for us (6 bools: left, right, jump, sprint, crouch, fire)
                if (data.action && this.autoMode && this.mario.active && !this.isDead) {
                    const act = data.action as boolean[];
                    const left = act[0] ?? false;
                    const right = act[1] ?? false;
                    const jump = act[2] ?? false;
                    const sprint = act[3] ?? false;
                    const crouch = act[4] ?? false;
                    const fire = act[5] ?? false;
                    this.autoAction = { left, right, jump, sprint, crouch };
                    if (fire && this.marioForm === 'fire' && !this.serverCrouching && this.time.now > this.fireCooldownUntil) {
                        this.shootFireball();
                        this.fireCooldownUntil = this.time.now + 180;
                    }
                }

                if (data.ai_model) {
                    const el = document.getElementById('ai-model-display');
                    if (el) {
                        let text = `model: ${data.ai_model}`;
                        const variant = (data as { ai_model_variant?: string }).ai_model_variant;
                        const step = (data as { ai_model_step?: number | null }).ai_model_step;
                        const parts: string[] = [];
                        if (variant) parts.push(variant);
                        if (step != null) parts.push(formatStepCount(step) + ' steps');
                        if (parts.length) text += ` (${parts.join(', ')})`;
                        el.textContent = text;
                    }
                }

                // Authoritative physics and game state (comes in both modes)
                const phys = data.physics ?? data;
                if (phys && phys.type === 'physics' && typeof phys.x === 'number') {
                    this.serverX = phys.x;
                    this.serverY = phys.y;
                    this.serverVx = phys.vx;
                    this.serverVy = phys.vy;
                    this.serverOnGround = phys.on_ground;
                    this.serverSkidding = !!phys.skidding;
                    this.serverCrouching = !!phys.crouching;
                    this.serverSprinting = !!phys.is_sprinting;
                    if (phys.form && phys.form !== this.marioForm) {
                        this.applyMarioForm(phys.form as MarioForm);
                    }
                    this.serverInvincible = !!phys.invincible;
                    this.serverStar = !!phys.star;
                    if (typeof phys.score === 'number') this.score = phys.score;
                    if (phys.flagpole_crossed && typeof phys.flagpole_score === 'number') {
                        this.playFlagpoleCelebration(phys.flagpole_score);
                    }
                    if (typeof phys.lives === 'number') this.lives = phys.lives;
                    if (typeof phys.timer === 'number') this.timer = phys.timer;
                    if (typeof phys.game_over === 'boolean') {
                        const wasGameOver = this.gameOver;
                        this.gameOver = phys.game_over;
                        if (this.gameOver && !wasGameOver && this.autoMode) {
                            this.time.delayedCall(1500, () => this.resetScene());
                        }
                    }
                    if (phys.timed_out && !this.isDead) this.die();
                    this.updateHudScoreLivesTimer();
                    if (Array.isArray(phys.block_events)) {
                        this.applyBlockEvents(phys.block_events);
                    }
                }
            };

        } catch (error) {
            console.error('Failed to initialize WebSocket:', error);
        }
    }

    /**
     * Phaser Arcade resolves X and Y overlap independently per-body.
     * When an entity rises along a wall of stacked tiles, its body can
     * briefly overlap the next tile at the seam and Phaser pushes it
     * downward ("seam catching").  Skip the collision when the entity is
     * clearly beside a tile (center X outside tile bounds) and the
     * vertical overlap is tiny (just entered the seam region).
     * Still used for enemy-vs-solid collisions.
     */
    private solidProcessCb: Phaser.Types.Physics.Arcade.ArcadePhysicsCallback = (
        entityObj,
        tileObj,
    ): boolean => {
        const mBody = (entityObj as Phaser.Physics.Arcade.Sprite).body as Phaser.Physics.Arcade.Body;
        const tBody = (tileObj as Phaser.Physics.Arcade.Sprite).body as Phaser.Physics.Arcade.StaticBody;

        if (mBody.velocity.y < 0) {
            const mCenterX = mBody.center.x;
            if (mCenterX < tBody.left || mCenterX > tBody.right) {
                const overlapY = mBody.bottom - tBody.top;
                if (overlapY > 0 && overlapY < 8) return false;
            }
        }

        return true;
    };

    /**
     * Read keyboard / auto-mode inputs and compute the current action index.
     * No physics are applied locally — the action is sent to the backend.
     */
    private readInputs(): void {
        if (!this.mario || !this.mario.active || this.isDead) return;

        const moveLeft = this.autoMode ? this.autoAction.left : (this.cursorKeys.left.isDown || this.keyA.isDown);
        const moveRight = this.autoMode ? this.autoAction.right : (this.cursorKeys.right.isDown || this.keyD.isDown);
        const jumpPressed = this.autoMode ? this.autoAction.jump : (this.cursorKeys.up.isDown || this.cursorKeys.space.isDown || this.keyW.isDown);
        const sprintPressed = this.autoMode ? this.autoAction.sprint : this.keyShift.isDown;
        const crouchPressed = this.autoMode ? this.autoAction.crouch : (this.cursorKeys.down.isDown || this.keyS.isDown);
        const firePressed = !this.autoMode && (this.keyJ.isDown || this.keyX.isDown);

        // Flip sprite based on direction (when skidding, applyServerState may override to face intended direction)
        if (moveLeft && !moveRight) this.mario.flipX = true;
        else if (moveRight && !moveLeft) this.mario.flipX = false;

        // Fireballs: manual play and when backend sends fire in auto mode (handled in onmessage)
        if (this.marioForm === 'fire' && firePressed && !this.prevFirePressed && this.time.now > this.fireCooldownUntil && !this.serverCrouching) {
            this.shootFireball();
            this.fireCooldownUntil = this.time.now + 180;
        }
        this.prevFirePressed = firePressed;

        // Factored action: [direction, jump, sprint, crouch, fire]
        const direction = moveLeft && !moveRight ? 1 : moveRight && !moveLeft ? 2 : 0;
        const jump = jumpPressed ? 1 : 0;
        const sprint = sprintPressed ? 1 : 0;
        const crouch = crouchPressed && this.marioForm !== 'small' ? 1 : 0;
        const fire = firePressed && this.marioForm === 'fire' && !this.serverCrouching ? 1 : 0;
        this.currentAction = [direction, jump, sprint, crouch, fire];
    }

    /**
     * Apply the latest server-authoritative position to the Mario sprite.
     * Handles sprint stretch, crouch squash, skid flip and particles.
     */
    private applyServerState(): void {
        if (!this.mario || !this.mario.active || this.isDead) return;
        this.mario.setPosition(this.serverX, this.serverY);

        if (this.serverCrouching) {
            this.mario.setScale(1, 0.6);
        } else if (this.serverSprinting && Math.abs(this.serverVx) >= 280) {
            this.mario.setScale(1.05, this.marioForm === 'small' ? 1 : 1.2);
        } else {
            this.mario.setScale(1, this.marioForm === 'small' ? 1 : 1.2);
        }

        if (this.serverSkidding) {
            this.mario.flipX = this.serverVx > 0;
            this.spawnSkidParticles();
        }
    }

    private skidParticleCooldown = 0;
    private spawnSkidParticles(): void {
        if (this.time.now < this.skidParticleCooldown) return;
        this.skidParticleCooldown = this.time.now + 50;
        const dx = (Math.random() - 0.5) * 20;
        const dust = this.add.circle(this.mario.x + dx, this.mario.y + 14, 4, 0x8B7355, 0.8);
        dust.setDepth(9);
        this.tweens.add({
            targets: dust,
            y: dust.y + 8,
            alpha: 0,
            scale: 1.5,
            duration: 120,
            onComplete: () => dust.destroy(),
        });
    }

    private collectCoin(_mario: any, coin: any): void {
        const coinSprite = coin as Phaser.Physics.Arcade.Sprite;
        const row = Math.floor(coinSprite.y / TILE_SIZE);
        const col = Math.floor(coinSprite.x / TILE_SIZE);
        this.collectedCoinCells.add(`${row}:${col}`);
        coinSprite.destroy();
        this.coinsCollected++;
        this.showFloatingScore(coinSprite.x, coinSprite.y, 200);
        // Score is authoritative from backend; still update coins and HUD placeholder until next snapshot
        this.updateHudScoreLivesTimer();
        const coinEl = document.getElementById('coins-display');
        if (coinEl) coinEl.textContent = `${this.coinsCollected}`;
    }

    private hitEnemy(_mario: any, enemy: any): void {
        if (this.isDead) return;

        const enemySprite = enemy as Phaser.Physics.Arcade.Sprite;
        const enemyType = enemySprite.getData('enemyType');
        const state: EnemyState = enemySprite.getData('state') ?? 'walk';

        const stompThreshold = TILE_SIZE * 0.5;
        const marioFeet = this.mario.y + TILE_SIZE * 0.41;
        const enemyTop = enemySprite.y - (TILE_SIZE / 2);
        const horizontalForgiveness = Math.abs(this.mario.x - enemySprite.x) <= TILE_SIZE * 1.0;
        const feetAboveEnemy = marioFeet <= enemyTop + stompThreshold;
        const movingDown = this.serverVy > 15;
        const clearlyOnTop = marioFeet < enemyTop + 8;
        const isStomp = feetAboveEnemy && horizontalForgiveness && (movingDown || clearlyOnTop);

        // Piranha: only harmful when emerging/exposed/retreating
        if (enemyType === 'piranha') {
            const pState = enemySprite.getData('state') as string;
            if (pState !== 'emerging' && pState !== 'exposed' && pState !== 'retreating') return;
            if (this.time.now < this.starUntil) {
                enemySprite.destroy();
                const { score, label, color } = this.getComboScoreAndAdvance();
                this.showFloatingScore(enemySprite.x, enemySprite.y - 16, score, label, color);
            } else {
                this.damageTakenThisFrame = true;
                if (this.marioForm === 'small') this.die();
            }
            this.updateHudScoreLivesTimer();
            return;
        }

        // Shell_idle: stomp = kill, else kick
        if (state === 'shell_idle') {
            if (isStomp) {
                enemySprite.destroy();
                this.stompThisFrame = true;
                const { score, label, color } = this.getComboScoreAndAdvance();
                this.showFloatingScore(enemySprite.x, enemySprite.y - 16, score, label, color);
            } else {
                const kickDir = this.mario.x > enemySprite.x ? 1 : -1;
                enemySprite.setData('state', 'shell_moving');
                enemySprite.setTexture('koopa_shell');
                enemySprite.setVelocityX(kickDir * SHELL_SPEED);
                this.showFloatingScore(enemySprite.x, enemySprite.y - 16, 200);
            }
            this.updateHudScoreLivesTimer();
            return;
        }

        // Shell_moving: stomp = stop shell, else damage
        if (state === 'shell_moving') {
            if (isStomp) {
                enemySprite.setData('state', 'shell_idle');
                enemySprite.setVelocityX(0);
                this.stompThisFrame = true;
                const { score, label, color } = this.getComboScoreAndAdvance();
                this.showFloatingScore(enemySprite.x, enemySprite.y - 16, score, label, color);
            } else {
                this.damageTakenThisFrame = true;
                if (this.marioForm === 'small') this.die();
            }
            this.updateHudScoreLivesTimer();
            return;
        }

        if (state !== 'walk') return;

        // Starman: kill enemy on contact
        if (this.time.now < this.starUntil) {
            if (enemyType === TILE_GOOMBA) {
                enemySprite.setData('state', 'squashed');
                enemySprite.setData('removeAt', this.time.now + 500);
                enemySprite.setTexture('goomba_squash');
                enemySprite.setVelocity(0, 0);
                enemySprite.body!.enable = false;
            } else {
                enemySprite.destroy();
            }
            this.showFloatingScore(enemySprite.x, enemySprite.y - 16, 200);
            this.updateHudScoreLivesTimer();
            return;
        }

        if (isStomp) {
            if (enemyType === TILE_GOOMBA) {
                enemySprite.setData('state', 'squashed');
                enemySprite.setData('removeAt', this.time.now + 500);
                enemySprite.setTexture('goomba_squash');
                enemySprite.setVelocity(0, 0);
                enemySprite.body!.enable = false;
            } else if (enemyType === TILE_KOOPA) {
                enemySprite.setData('state', 'shell_idle');
                enemySprite.setTexture('koopa_shell');
                enemySprite.setVelocity(0, 0);
            } else {
                enemySprite.destroy();
            }
            this.stompThisFrame = true;
            const { score, label, color } = this.getComboScoreAndAdvance();
            this.showFloatingScore(enemySprite.x, enemySprite.y - 16, score, label, color);
            this.updateHudScoreLivesTimer();
        } else {
            this.damageTakenThisFrame = true;
            if (this.marioForm === 'small') this.die();
        }
    }

    private die(): void {
        if (this.isDead) return;
        this.isDead = true;

        this.mario.setTint(0xff0000);

        if (!this.gameOver) {
            this.time.delayedCall(1500, () => {
                this.respawn();
            });
        }
    }

    private respawn(): void {
        this.isDead = false;
        this.mario.clearTint();
        if (this.gameOver) return;

        // Clear AI control state so we don't reuse the last pre-death action (e.g. "run right").
        // The next backend response will set a fresh autoAction.
        this.autoAction = { left: false, right: false, jump: false, sprint: false, crouch: false };

        // Tell backend to reset physics (score/lives/timer stay on server until full reset)
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.waitingForResetAck = true;
            this.ws.send(JSON.stringify({
                type: 'reset',
                map_seed: this.mapSeed,
            }));
        }
        this.serverX = 100;
        this.serverY = 300;
        this.serverVx = 0;
        this.serverVy = 0;
        this.mario.setPosition(100, 300);

        this.applyMarioForm('small');
    }

    public resetScene(): void {
        this.mario.setPosition(100, 300);
        this.isDead = false;
        this.gameOver = false;
        this.lives = 3;
        this.timer = 400;
        this.score = 0;
        this.distanceTraveled = 0;
        this.maxDistanceReached = 0;
        this.currentChunkId = 0;
        this.coinsCollected = 0;
        this.startTime = Date.now();

        this.solidGroup.clear(true, true);
        this.coinGroup.clear(true, true);
        this.enemyGroup.clear(true, true);
        this.powerupGroup.clear(true, true);
        this.fireballGroup.clear(true, true);
        this.chunks.clear();
        this.loadingChunks.clear();
        this.solidByCell.clear();
        this.questionBlocks = [];
        this.brickBlocks = [];
        this.clearedCells = [];
        this.collectedCoinCells.clear();
        this.comboCount = 0;
        this.chunkLoadFailures = 0;
        this.mapSeed = Math.floor(Math.random() * 1_000_000_000);
        this.setMapStatus(`Map status: loading chunks (seed ${this.mapSeed})...`);

        this.applyMarioForm('small');
        this.starUntil = 0;
        this.invincibleUntil = 0;
        this.updateHudScoreLivesTimer();

        this.serverX = 100;
        this.serverY = 300;
        this.serverVx = 0;
        this.serverVy = 0;

        // Tell backend to reset physics with new seed (resets score, lives, timer)
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.waitingForResetAck = true;
            this.ws.send(JSON.stringify({
                type: 'reset',
                map_seed: this.mapSeed,
            }));
        }

        this.loadChunk(0);
        this.loadChunk(1);
        this.loadChunk(2);
    }

    private setMapStatus(message: string, isError = false): void {
        const el = document.getElementById('map-status');
        if (!el) return;
        el.textContent = message;
        if (isError) el.classList.add('error');
        else el.classList.remove('error');
    }

    private validateChunkPayload(raw: ChunkData, expectedChunkId: number): ChunkData {
        const cid = Number(raw?.chunk_id);
        const width = Number(raw?.width);
        const height = Number(raw?.height);
        const tiles = raw?.tiles;

        if (!Number.isInteger(cid) || !Number.isInteger(width) || !Number.isInteger(height)) {
            throw new Error(`Invalid chunk header for ${expectedChunkId}`);
        }
        if (!Array.isArray(tiles) || tiles.length !== height) {
            throw new Error(`Invalid tiles height for chunk ${expectedChunkId}`);
        }
        if (cid !== expectedChunkId) {
            throw new Error(`Unexpected chunk_id ${cid}, expected ${expectedChunkId}`);
        }
        if (width <= 0 || height <= 0) {
            throw new Error(`Non-positive dimensions for chunk ${expectedChunkId}`);
        }

        const normalizedTiles: number[][] = [];
        for (const row of tiles) {
            if (!Array.isArray(row) || row.length !== width) {
                throw new Error(`Invalid row width in chunk ${expectedChunkId}`);
            }
            const normalizedRow = row.map((cell) => {
                const n = Number(cell);
                if (!Number.isFinite(n)) throw new Error(`Non-numeric tile in chunk ${expectedChunkId}`);
                return Math.max(0, Math.floor(n));
            });
            normalizedTiles.push(normalizedRow);
        }

        return { chunk_id: cid, width, height, tiles: normalizedTiles };
    }

    private createViewGrid(): void {
        const gridSize = 11;
        const cellSize = 15;
        const spacing = 2;
        const offsetX = VIEWPORT_WIDTH - (gridSize * (cellSize + spacing)) - 10;
        const offsetY = 10;

        this.viewGridContainer = this.add.container(offsetX, offsetY);
        this.viewGridContainer.setScrollFactor(0);
        this.viewGridContainer.setDepth(100);

        for (let row = 0; row < gridSize; row++) {
            for (let col = 0; col < gridSize; col++) {
                const cell = this.add.rectangle(
                    col * (cellSize + spacing),
                    row * (cellSize + spacing),
                    cellSize,
                    cellSize,
                    0x333333
                );
                cell.setOrigin(0, 0);
                cell.setScrollFactor(0);
                this.viewGridContainer.add(cell);
                this.viewGridTiles.push(cell);
            }
        }
    }

    private async loadChunk(chunkId: number): Promise<void> {
        if (this.chunks.has(chunkId) || this.loadingChunks.has(chunkId)) return;
        this.loadingChunks.add(chunkId);

        try {
            const raw = await this.fetchChunkWithFallback(chunkId);
            const data = this.validateChunkPayload(raw, chunkId);
            this.chunks.set(chunkId, data);
            const solidCount = this.renderChunk(data);
            if (chunkId === 0 && solidCount === 0) {
                const msg = 'Map status: chunk 0 loaded without solids';
                this.setMapStatus(msg, true);
                console.error(msg, data);
            } else if (chunkId === 0) {
                this.setMapStatus(`Map status: loaded chunk 0 (${solidCount} solid tiles, seed ${this.mapSeed})`);
            }
        } catch (error) {
            this.chunkLoadFailures += 1;
            this.setMapStatus(
                `Map status: failed to load chunk ${chunkId} (${this.chunkLoadFailures} failures)`,
                true
            );
            console.error(`Failed to load chunk ${chunkId}:`, error);
        } finally {
            this.loadingChunks.delete(chunkId);
        }
    }

    private async fetchChunkWithFallback(chunkId: number): Promise<ChunkData> {
        const q = `seed=${encodeURIComponent(this.mapSeed)}`;
        const candidates = [
            `/api/chunk/${chunkId}?${q}`,
            `http://${window.location.hostname}:8000/api/chunk/${chunkId}?${q}`,
        ];

        let lastError: unknown = null;
        for (const url of candidates) {
            try {
                const response = await fetch(url);
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}`);
                }
                return (await response.json()) as ChunkData;
            } catch (error) {
                lastError = error;
            }
        }
        throw lastError ?? new Error('Unable to load chunk from any backend endpoint');
    }

    private renderChunk(chunk: ChunkData): number {
        const chunkX = chunk.chunk_id * TILES_PER_CHUNK * TILE_SIZE;
        const brick1upCells = chunk.brick_1up_cells ?? [];
        let solidCount = 0;

        for (let row = 0; row < chunk.height; row++) {
            for (let col = 0; col < chunk.width; col++) {
                const tileId = chunk.tiles[row][col];
                if (tileId !== 0) {
                    const isSolid = this.createTile(col, row, tileId, chunkX, brick1upCells);
                    if (isSolid) solidCount += 1;
                }
            }
        }

        for (const [row, col] of (chunk.piranha_pipes ?? [])) {
            const x = chunkX + col * TILE_SIZE + TILE_SIZE / 2;
            const y = row * TILE_SIZE + TILE_SIZE / 2;
            const piranha = this.enemyGroup.create(x, y, 'piranha') as Phaser.Physics.Arcade.Sprite;
            piranha.setData('enemyType', 'piranha');
            piranha.setData('state', 'hidden');
            piranha.setData('pipeY', y);
            piranha.setData('stateSince', this.time.now);
            piranha.setVelocity(0, 0);
            (piranha.body as Phaser.Physics.Arcade.Body).allowGravity = false;
        }
        return solidCount;
    }

    private createTile(col: number, row: number, tileId: number, offsetX: number, brick1upCells: [number, number][] = []): boolean {
        const x = offsetX + col * TILE_SIZE + TILE_SIZE / 2;
        const y = row * TILE_SIZE + TILE_SIZE / 2;
        const globalCol = Math.floor((offsetX + col * TILE_SIZE) / TILE_SIZE);
        const cellKey = `${row}:${globalCol}`;

        let textureKey: string = '';

        switch (tileId) {
            case TILE_GROUND: textureKey = 'ground'; break;
            case TILE_BLOCK:
            case TILE_BRICK_COIN:
            case TILE_BRICK_1UP:
                textureKey = 'brick'; break;
            case TILE_QUESTION: textureKey = 'question'; break;
            case TILE_QUESTION_USED: textureKey = 'question_used'; break;
            case TILE_QUESTION_MULTI: textureKey = 'question_multi'; break;
            case TILE_QUESTION_POWER: textureKey = 'question_power'; break;
            case TILE_PIPE_LEFT: textureKey = 'pipe_left'; break;
            case TILE_PIPE_MIDDLE: textureKey = 'pipe_middle'; break;
            case TILE_PIPE_RIGHT: textureKey = 'pipe_right'; break;
            case TILE_GOOMBA: textureKey = 'goomba'; break;
            case TILE_BULLET: textureKey = 'bill'; break;
            case TILE_KOOPA: textureKey = 'koopa'; break;
            case TILE_FLAGPOLE: textureKey = 'flagpole'; break;
            case TILE_COIN: textureKey = 'coin'; break;
        }

            if (textureKey) {
            const isSolid = [
                TILE_GROUND, TILE_BLOCK, TILE_QUESTION, TILE_QUESTION_USED, TILE_QUESTION_MULTI, TILE_QUESTION_POWER,
                TILE_BRICK_COIN, TILE_BRICK_1UP,
                TILE_PIPE_LEFT, TILE_PIPE_MIDDLE, TILE_PIPE_RIGHT,
                TILE_FLAGPOLE
            ].includes(tileId);
            const isCoin = tileId === TILE_COIN;
            const isEnemy = tileId === TILE_GOOMBA || tileId === TILE_BULLET || tileId === TILE_KOOPA;

            if (isSolid) {
                const tile = this.solidGroup.create(x, y, textureKey) as Phaser.Physics.Arcade.Sprite;
                tile.setImmovable(true);
                tile.setData('tileId', tileId);
                if (tileId === TILE_BLOCK || tileId === TILE_BRICK_COIN || tileId === TILE_BRICK_1UP) {
                    const has1up = tileId === TILE_BRICK_1UP || brick1upCells.some(([r, c]) => r === row && c === col);
                    if (has1up) tile.setData('brick1up', true);
                    this.brickBlocks.push(tile);
                } else if (tileId === TILE_QUESTION) {
                    tile.setData('questionType', 'single');
                    tile.setData('used', false);
                    tile.setData('coinsLeft', 1);
                    this.questionBlocks.push(tile);
                } else if (tileId === TILE_QUESTION_MULTI) {
                    tile.setData('questionType', 'multi');
                    tile.setData('used', false);
                    tile.setData('coinsLeft', 12);
                    tile.setData('multiUntil', 0);
                    this.questionBlocks.push(tile);
                } else if (tileId === TILE_QUESTION_POWER) {
                    tile.setData('questionType', 'power');
                    tile.setData('used', false);
                    this.questionBlocks.push(tile);
                }
                tile.refreshBody();
                this.solidByCell.set(cellKey, tile);
                return true;
            } else if (isCoin) {
                const coin = this.coinGroup.create(x, y, textureKey) as Phaser.Physics.Arcade.Sprite;
                coin.refreshBody();
            } else if (isEnemy) {
                const enemy = this.enemyGroup.create(x, y, textureKey) as Phaser.Physics.Arcade.Sprite;
                enemy.setData('enemyType', tileId);
                enemy.setData('state', 'walk');
                enemy.setData('removeAt', 0);
                const body = enemy.body as Phaser.Physics.Arcade.Body;
                body.setSize(TILE_SIZE * 0.72, TILE_SIZE * 0.72, true);
                if (tileId === TILE_GOOMBA || tileId === TILE_KOOPA) {
                    enemy.setVelocityX(-GOOMBA_SPEED);
                    enemy.setCollideWorldBounds(false);
                    enemy.setGravityY(0);
                } else {
                    enemy.setVelocityX(-120);
                    enemy.setGravityY(-GRAVITY);
                }
            } else {
                this.add.sprite(x, y, textureKey);
            }
        }
        return false;
    }

    private readonly PIRANHA_HIDDEN_S = 2.0;
    private readonly PIRANHA_EMERGE_S = 0.5;
    private readonly PIRANHA_EXPOSED_S = 1.5;
    private readonly PIRANHA_RETREAT_S = 0.5;

    private updateEnemies(): void {
        this.enemyGroup.children.each((obj) => {
            const enemy = obj as Phaser.Physics.Arcade.Sprite;
            if (!enemy.active) return true;
            const enemyType = enemy.getData('enemyType');
            const state: EnemyState = enemy.getData('state') ?? 'walk';

            if (enemyType === 'piranha') {
                const pipeY = enemy.getData('pipeY') as number;
                const stateSince = enemy.getData('stateSince') as number;
                let elapsed = (this.time.now - stateSince) / 1000;
                const nearPipe = Math.abs(this.mario.x - enemy.x) <= TILE_SIZE && this.serverOnGround;
                if (state === 'hidden') {
                    if (nearPipe) enemy.setData('stateSince', this.time.now);
                    else if (elapsed >= this.PIRANHA_HIDDEN_S) {
                        enemy.setData('state', 'emerging');
                        enemy.setData('stateSince', this.time.now);
                    }
                    enemy.y = pipeY + 20;
                } else if (state === 'emerging') {
                    elapsed = (this.time.now - stateSince) / 1000;
                    if (elapsed >= this.PIRANHA_EMERGE_S) {
                        enemy.setData('state', 'exposed');
                        enemy.setData('stateSince', this.time.now);
                        enemy.y = pipeY;
                    } else {
                        enemy.y = pipeY + 20 - (elapsed / this.PIRANHA_EMERGE_S) * 20;
                    }
                } else if (state === 'exposed') {
                    elapsed = (this.time.now - stateSince) / 1000;
                    enemy.y = pipeY;
                    if (elapsed >= this.PIRANHA_EXPOSED_S) {
                        enemy.setData('state', 'retreating');
                        enemy.setData('stateSince', this.time.now);
                    }
                } else if (state === 'retreating') {
                    elapsed = (this.time.now - stateSince) / 1000;
                    if (elapsed >= this.PIRANHA_RETREAT_S) {
                        enemy.setData('state', 'hidden');
                        enemy.setData('stateSince', this.time.now);
                        enemy.y = pipeY + 20;
                    } else {
                        enemy.y = pipeY + (elapsed / this.PIRANHA_RETREAT_S) * 20;
                    }
                }
                return true;
            }

            if (state === 'squashed' && this.time.now >= (enemy.getData('removeAt') ?? 0)) {
                enemy.setData('state', 'dead');
                enemy.destroy();
            }
            return true;
        });
    }

    private updatePowerups(): void {
        this.powerupGroup.children.each((obj) => {
            const p = obj as Phaser.Physics.Arcade.Sprite;
            if (!p.active) return true;
            const type = p.getData('powerType') as PowerupType;
            const body = p.body as Phaser.Physics.Arcade.Body;
            if (type === 'mushroom') {
                if (body.blocked.left || body.blocked.right) {
                    p.setVelocityX(-body.velocity.x || 80);
                }
            } else if (type === 'starman') {
                if (body.blocked.left || body.blocked.right) {
                    p.setVelocityX(-body.velocity.x || 100);
                }
                if (body.blocked.down && body.velocity.y >= 0) {
                    p.setVelocityY(-260);
                }
            } else if (type === 'flower') {
                p.setVelocity(0, 0);
                body.allowGravity = false;
            }
            return true;
        });
    }

    private handleQuestionBlockHits(): void {
        // Require upward motion (serverVy negative when going up)
        if (this.serverVy >= 0) return;
        const marioTop = this.mario.y - TILE_SIZE * 0.41;
        const marioX = this.mario.x;
        // Wide band so blocks one tile above ground are hittable when jumping from below
        const hitVerticalBand = TILE_SIZE * 1.6;
        const hitVerticalCeiling = TILE_SIZE * 0.5;

        for (const block of this.questionBlocks) {
            if (!block.active || block.getData('used')) continue;
            const cooldownUntil = block.getData('hitCooldownUntil') ?? 0;
            if (this.time.now < cooldownUntil) continue;
            const inX = Math.abs(block.x - marioX) <= TILE_SIZE * 0.55;
            const blockBottom = block.y + TILE_SIZE / 2;
            const touchingFromBelow = marioTop >= blockBottom - hitVerticalBand && marioTop <= blockBottom + hitVerticalCeiling;
            if (inX && touchingFromBelow) {
                this.playBlockBumpTween(block);
                this.activateQuestionBlock(block);
                block.setData('hitCooldownUntil', this.time.now + 140);
                break;
            }
        }

        for (const block of this.brickBlocks) {
            if (!block.active) continue;
            const cooldownUntil = block.getData('hitCooldownUntil') ?? 0;
            if (this.time.now < cooldownUntil) continue;
            const inX = Math.abs(block.x - marioX) <= TILE_SIZE * 0.55;
            const blockBottom = block.y + TILE_SIZE / 2;
            const touchingFromBelow = marioTop >= blockBottom - hitVerticalBand && marioTop <= blockBottom + hitVerticalCeiling;
            if (inX && touchingFromBelow) {
                block.setData('hitCooldownUntil', this.time.now + 120);
                const brick1up = block.getData('brick1up');
                if (brick1up) {
                    this.spawnPowerup('1up', block.x, block.y - TILE_SIZE);
                    this.brickBreakThisFrame = false;
                    this.breakBrickBlock(block);
                } else if (this.marioForm === 'super' || this.marioForm === 'fire') {
                    this.brickBreakThisFrame = true;
                    this.breakBrickBlock(block);
                } else {
                    this.playBlockBumpTween(block);
                }
                break;
            }
        }
    }

    private playBlockBumpTween(block: Phaser.Physics.Arcade.Sprite): void {
        const startY = block.y;
        this.tweens.add({
            targets: block,
            y: startY - 4,
            duration: 60,
            yoyo: true,
            ease: 'Quad.easeOut',
            onComplete: () => block.setY(startY),
        });
    }

    /** Apply server-authoritative block_events (break, bump, reveal). */
    private applyBlockEvents(events: Array<{ type: string; row: number; col: number }>): void {
        for (const ev of events) {
            const { type, row, col } = ev;
            const cellKey = `${row}:${col}`;
            const x = col * TILE_SIZE + TILE_SIZE / 2;
            const y = row * TILE_SIZE + TILE_SIZE / 2;

            if (type === 'break') {
                const sprite = this.solidByCell.get(cellKey);
                if (sprite && sprite.active) {
                    this.clearedCells.push([row, col]);
                    this.solidByCell.delete(cellKey);
                    const idx = this.brickBlocks.indexOf(sprite as Phaser.Physics.Arcade.Sprite);
                    if (idx >= 0) this.brickBlocks.splice(idx, 1);
                    this.spawnBrickDebris(x, y);
                    sprite.destroy();
                }
            } else if (type === 'bump') {
                const sprite = this.solidByCell.get(cellKey);
                if (sprite && sprite.active) {
                    this.playBlockBumpTween(sprite as Phaser.Physics.Arcade.Sprite);
                    this.killEnemiesAboveCell(row, col);
                }
            } else if (type === 'reveal') {
                if (!this.solidByCell.has(cellKey)) {
                    const tile = this.solidGroup.create(x, y, 'question_used') as Phaser.Physics.Arcade.Sprite;
                    tile.setImmovable(true);
                    tile.setData('tileId', TILE_QUESTION_USED);
                    tile.refreshBody();
                    this.solidByCell.set(cellKey, tile);
                }
            }
        }
    }

    private spawnBrickDebris(x: number, y: number): void {
        for (let i = 0; i < 4; i++) {
            const dx = (i % 2 === 0 ? 1 : -1) * (30 + Math.random() * 25);
            const debris = this.add.rectangle(x + (i - 2) * 6, y, 8, 8, 0x8B4513);
            debris.setDepth(15);
            this.tweens.add({
                targets: debris,
                x: debris.x + dx,
                y: debris.y + 120,
                alpha: 0,
                duration: 350,
                ease: 'Quad.easeIn',
                onComplete: () => debris.destroy(),
            });
        }
    }

    /** Enemies standing on a bumped brick get knocked out (classic NES). */
    private killEnemiesAboveCell(row: number, col: number): void {
        const cellCenterX = col * TILE_SIZE + TILE_SIZE / 2;
        const cellTop = row * TILE_SIZE;
        this.enemyGroup.children.each((obj) => {
            const enemy = obj as Phaser.Physics.Arcade.Sprite;
            if (!enemy.active) return true;
            const ex = enemy.x;
            const ey = enemy.y;
            const half = TILE_SIZE * 0.4;
            if (Math.abs(ex - cellCenterX) < TILE_SIZE * 0.6 && ey - half <= cellTop + 8 && ey + half >= cellTop) {
                enemy.setData('state', 'squashed');
                enemy.setData('removeAt', this.time.now + 500);
                if (enemy.getData('enemyType') === TILE_GOOMBA) {
                    enemy.setTexture('goomba_squash');
                    enemy.setVelocity(0, 0);
                    (enemy.body as Phaser.Physics.Arcade.Body).enable = false;
                } else {
                    enemy.destroy();
                }
            }
            return true;
        });
    }

    private breakBrickBlock(block: Phaser.Physics.Arcade.Sprite): void {
        const x = block.x;
        const y = block.y;
        const row = Math.floor(y / TILE_SIZE);
        const col = Math.floor(x / TILE_SIZE);
        this.clearedCells.push([row, col]);
        const cellKey = `${row}:${col}`;
        this.solidByCell.delete(cellKey);
        this.brickBlocks.splice(this.brickBlocks.indexOf(block), 1);
        for (let i = 0; i < 4; i++) {
            const dx = (i % 2 === 0 ? 1 : -1) * (30 + Math.random() * 25);
            const debris = this.add.rectangle(x + (i - 2) * 6, y, 8, 8, 0x8B4513);
            debris.setDepth(15);
            this.tweens.add({
                targets: debris,
                x: debris.x + dx,
                y: debris.y + 120,
                duration: 350,
                ease: 'Quad.easeIn',
                onComplete: () => debris.destroy(),
            });
        }
        block.destroy();
    }

    private activateQuestionBlock(block: Phaser.Physics.Arcade.Sprite): void {
        const qType = block.getData('questionType');
        if (qType === 'single') {
            this.rewardCoin(200);
            this.setQuestionUsed(block);
        } else if (qType === 'multi') {
            if ((block.getData('multiUntil') ?? 0) <= this.time.now) {
                block.setData('multiUntil', this.time.now + 3500);
            }
            const coinsLeft = Math.max(0, (block.getData('coinsLeft') ?? 0) - 1);
            if (this.time.now <= (block.getData('multiUntil') ?? 0) && coinsLeft >= 0) {
                this.rewardCoin(200);
                block.setData('coinsLeft', coinsLeft);
            }
            if (coinsLeft <= 0 || this.time.now > (block.getData('multiUntil') ?? 0)) {
                this.setQuestionUsed(block);
            }
        } else if (qType === 'power') {
            let power: PowerupType = this.marioForm === 'small' ? 'mushroom' : 'flower';
            if (Math.random() < 0.15) power = 'starman';
            this.spawnPowerup(power, block.x, block.y - TILE_SIZE);
            this.setQuestionUsed(block);
        }
    }

    private setQuestionUsed(block: Phaser.Physics.Arcade.Sprite): void {
        block.setData('used', true);
        block.setTexture('question_used');
        block.setData('tileId', TILE_QUESTION_USED);
    }

    private spawnPowerup(type: PowerupType, x: number, y: number): void {
        const texture = type === 'mushroom' ? 'mushroom' : type === 'flower' ? 'flower' : type === '1up' ? '1up_mushroom' : 'starman';
        const p = this.powerupGroup.create(x, y + TILE_SIZE * 0.45, texture) as Phaser.Physics.Arcade.Sprite;
        p.setData('powerType', type);
        p.setDepth(9);
        const body = p.body as Phaser.Physics.Arcade.Body;
        body.setSize(TILE_SIZE * 0.7, TILE_SIZE * 0.7, true);
        body.enable = false;
        const emergeY = y - TILE_SIZE * 0.05;
        this.tweens.add({
            targets: p,
            y: emergeY,
            duration: 180,
            ease: 'Sine.out',
            onComplete: () => {
                if (!p.active) return;
                body.enable = true;
                if (type === 'mushroom' || type === '1up') {
                    p.setVelocity(80, 0);
                    body.allowGravity = true;
                } else if (type === 'flower') {
                    p.setVelocity(0, 0);
                    body.allowGravity = false;
                } else {
                    p.setVelocity(100, -260);
                    body.allowGravity = true;
                    p.setBounce(0.2, 0.8);
                }
            },
        });
    }

    private collectPowerup(_mario: any, powerup: any): void {
        const p = powerup as Phaser.Physics.Arcade.Sprite;
        const type = p.getData('powerType') as PowerupType;
        this.powerupThisFrame = true;
        this.powerupTypeThisFrame = type;
        if (type === '1up') {
            this.showFloatingScore(p.x, p.y - 24, 0, '1-UP');
            this.lives += 1;
        } else {
            this.showFloatingScore(p.x, p.y - 16, 1000);
        }
        if (type === 'mushroom') {
            this.applyMarioForm('super');
        } else if (type === 'flower') {
            this.applyMarioForm('fire');
        } else if (type === 'starman') {
            this.starUntil = this.time.now + 8000;
            this.invincibleUntil = this.time.now + 8000;
        }
        p.destroy();
        this.updateHudScoreLivesTimer();
    }

    private onEnemySolidCollision(enemyObj: any, _solidObj: any): void {
        const enemy = enemyObj as Phaser.Physics.Arcade.Sprite;
        const enemyType = enemy.getData('enemyType');
        const state = enemy.getData('state') as EnemyState;
        if (enemyType === TILE_BULLET) {
            this.spawnExplosion(enemy.x, enemy.y);
            enemy.destroy();
            return;
        }
        const body = enemy.body as Phaser.Physics.Arcade.Body;
        if (enemyType === TILE_KOOPA && state === 'shell_moving') {
            if (body.blocked.left && body.velocity.x <= 0) {
                enemy.setVelocityX(SHELL_SPEED);
            } else if (body.blocked.right && body.velocity.x >= 0) {
                enemy.setVelocityX(-SHELL_SPEED);
            }
            return;
        }
        if (enemyType !== TILE_GOOMBA && enemyType !== TILE_KOOPA) return;
        if (body.blocked.left && body.velocity.x <= 0) {
            enemy.setVelocityX(GOOMBA_SPEED);
            enemy.flipX = true;
        } else if (body.blocked.right && body.velocity.x >= 0) {
            enemy.setVelocityX(-GOOMBA_SPEED);
            enemy.flipX = false;
        }
    }

    private onEnemyEnemyCollision(aObj: any, bObj: any): void {
        const a = aObj as Phaser.Physics.Arcade.Sprite;
        const b = bObj as Phaser.Physics.Arcade.Sprite;
        if (!a.active || !b.active) return;
        const aType = a.getData('enemyType');
        const bType = b.getData('enemyType');
        const aState = a.getData('state') as EnemyState;
        const bState = b.getData('state') as EnemyState;
        if (aType === TILE_BULLET) {
            this.spawnExplosion(a.x, a.y);
            a.destroy();
            return;
        }
        if (bType === TILE_BULLET) {
            this.spawnExplosion(b.x, b.y);
            b.destroy();
            return;
        }
        if (aType === TILE_KOOPA && aState === 'shell_moving') {
            if (bType === TILE_KOOPA && bState === 'shell_moving') {
                this.spawnExplosion((a.x + b.x) / 2, (a.y + b.y) / 2);
                a.destroy();
                b.destroy();
            } else {
                b.destroy();
                this.showFloatingScore(b.x, b.y - 16, 200);
            }
            return;
        }
        if (bType === TILE_KOOPA && bState === 'shell_moving') {
            a.destroy();
            this.showFloatingScore(a.x, a.y - 16, 200);
            return;
        }
        // Walking enemies bounce off each other
        const aWalking = (aType === TILE_GOOMBA || (aType === TILE_KOOPA && aState === 'walk'));
        const bWalking = (bType === TILE_GOOMBA || (bType === TILE_KOOPA && bState === 'walk'));
        if (aWalking && bWalking) {
            // Head-on: left moves right, right moves left → reverse both
            // unless one is against a wall → pause the blocked one, push the other away
            const left = a.x <= b.x ? a : b;
            const right = a.x <= b.x ? b : a;
            const leftBody = left.body as Phaser.Physics.Arcade.Body;
            const rightBody = right.body as Phaser.Physics.Arcade.Body;
            const leftBlockedLeft = leftBody.blocked.left;
            const rightBlockedRight = rightBody.blocked.right;

            if (leftBody.velocity.x > 0 && rightBody.velocity.x < 0) {
                // Head-on
                if (leftBlockedLeft) {
                    leftBody.velocity.x = 0;
                    rightBody.velocity.x = GOOMBA_SPEED;
                } else if (rightBlockedRight) {
                    leftBody.velocity.x = -GOOMBA_SPEED;
                    rightBody.velocity.x = 0;
                } else {
                    leftBody.velocity.x = -GOOMBA_SPEED;
                    rightBody.velocity.x = GOOMBA_SPEED;
                }
            } else {
                // Same direction / stuck: push apart, respecting walls
                if (leftBlockedLeft) {
                    leftBody.velocity.x = 0;
                    rightBody.velocity.x = GOOMBA_SPEED;
                } else if (rightBlockedRight) {
                    leftBody.velocity.x = -GOOMBA_SPEED;
                    rightBody.velocity.x = 0;
                } else {
                    leftBody.velocity.x = -GOOMBA_SPEED;
                    rightBody.velocity.x = GOOMBA_SPEED;
                }
            }
            left.flipX = leftBody.velocity.x > 0;
            right.flipX = rightBody.velocity.x > 0;
        }
    }

    private onPowerupSolidCollision(powerObj: any, _solidObj: any): void {
        const p = powerObj as Phaser.Physics.Arcade.Sprite;
        const t = p.getData('powerType') as PowerupType;
        if (!t || t === 'flower') return;  // mushroom, starman, 1up: bounce off walls
        const body = p.body as Phaser.Physics.Arcade.Body;
        if (body.blocked.left || body.blocked.right) {
            p.setVelocityX(-body.velocity.x || 80);
        }
    }

    private shootFireball(): void {
        if (this.fireballGroup.count >= 2) return;
        const dir = this.mario.flipX ? -1 : 1;
        const f = this.fireballGroup.create(this.mario.x + dir * 16, this.mario.y - 2, 'fireball') as Phaser.Physics.Arcade.Sprite;
        f.setDepth(9);
        f.setData('bounces', 0);
        const body = f.body as Phaser.Physics.Arcade.Body;
        body.setSize(12, 12, true);
        f.setVelocity(dir * 360, -90);
        f.setBounce(1, 0.8);
        f.setGravityY(850);
    }

    private onFireballSolidCollision(fireObj: any, _solidObj: any): void {
        const f = fireObj as Phaser.Physics.Arcade.Sprite;
        const body = f.body as Phaser.Physics.Arcade.Body;
        const hitWall = body.blocked.left || body.blocked.right;
        if (hitWall) {
            this.spawnExplosion(f.x, f.y);
            f.destroy();
            return;
        }
        const bounces = (f.getData('bounces') as number) ?? 0;
        const nextBounces = bounces + 1;
        f.setData('bounces', nextBounces);
        if (nextBounces >= 3) {
            this.spawnExplosion(f.x, f.y);
            f.destroy();
        }
    }

    private onFireballHitEnemy(fireObj: any, enemyObj: any): void {
        const f = fireObj as Phaser.Physics.Arcade.Sprite;
        const e = enemyObj as Phaser.Physics.Arcade.Sprite;
        this.showFloatingScore(e.x, e.y - 16, 200);
        this.updateHudScoreLivesTimer();
        this.spawnExplosion(e.x, e.y);
        e.destroy();
        f.destroy();
    }

    private spawnExplosion(x: number, y: number): void {
        const boom = this.add.circle(x, y, 6, 0xffcc55, 0.95);
        boom.setDepth(20);
        this.tweens.add({
            targets: boom,
            scale: 3,
            alpha: 0,
            duration: 160,
            onComplete: () => boom.destroy(),
        });
    }

    private applyMarioForm(form: MarioForm): void {
        this.marioForm = form;
        if (form === 'small') {
            this.mario.setScale(1, 1);
            this.mario.clearTint();
        } else if (form === 'super') {
            this.mario.setScale(1, 1.2);
            this.mario.setTint(0xdff7ff);
        } else {
            this.mario.setScale(1, 1.2);
            this.mario.setTint(0xffb34d);
        }
    }

    private handleInvincibilityVisuals(): void {
        const starActive = this.serverStar || this.time.now < this.starUntil;
        const invincibleActive = this.serverInvincible || this.time.now < this.invincibleUntil;
        if (starActive) {
            const pulse = Math.floor(this.time.now / 80) % 2 === 0;
            this.mario.setTint(pulse ? 0xffff66 : 0x66ffff);
        } else if (invincibleActive) {
            const pulse = Math.floor(this.time.now / 100) % 2 === 0;
            this.mario.setAlpha(pulse ? 0.5 : 1);
        } else {
            this.mario.setAlpha(1);
            if (this.marioForm === 'small') this.mario.clearTint();
            if (this.marioForm === 'super') this.mario.setTint(0xdff7ff);
            if (this.marioForm === 'fire') this.mario.setTint(0xffb34d);
        }
    }

    private rewardCoin(scoreGain: number): void {
        this.coinsCollected += 1;
        this.showFloatingScore(this.mario.x, this.mario.y - 24, scoreGain);
        this.updateHudScoreLivesTimer();
        const coinEl = document.getElementById('coins-display');
        if (coinEl) coinEl.textContent = `${this.coinsCollected}`;
    }

    private updateHudScoreLivesTimer(): void {
        const scoreEl = document.getElementById('score-display');
        if (scoreEl) scoreEl.textContent = `${this.score}`.padStart(6, '0').slice(-6);
        const livesEl = document.getElementById('lives-display');
        if (livesEl) livesEl.textContent = `${this.lives}`;
        const timerEl = document.getElementById('timer-display');
        if (timerEl) {
            timerEl.textContent = `${this.timer}`;
            timerEl.classList.toggle('timer-low', this.timer < 100);
        }
        const gameOverEl = document.getElementById('game-over-overlay');
        if (gameOverEl) gameOverEl.style.display = this.gameOver ? 'flex' : 'none';
    }

    private showFloatingScore(x: number, y: number, points: number, customText?: string, colorHex = '#ffff00'): void {
        const label = customText ?? `+${points}`;
        const text = this.add.text(x, y, label, {
            fontSize: '14px',
            color: colorHex,
            stroke: '#000',
            strokeThickness: 2,
        }).setOrigin(0.5).setDepth(50);
        this.tweens.add({
            targets: text,
            y: y - 30,
            alpha: 0,
            duration: 600,
            onComplete: () => text.destroy(),
        });
    }

    private playFlagpoleCelebration(flagpoleScore: number): void {
        this.showFloatingScore(this.mario.x, this.mario.y - 24, flagpoleScore, `+${flagpoleScore}`, '#ffd700');
        this.updateHudScoreLivesTimer();
        const msg = this.add.text(this.cameras.main.scrollX + VIEWPORT_WIDTH / 2, 120, 'Flagpole!', {
            fontSize: '24px',
            color: '#ffd700',
            stroke: '#000',
            strokeThickness: 3,
        }).setOrigin(0.5).setDepth(100);
        this.tweens.add({
            targets: msg,
            alpha: 0,
            y: msg.y - 40,
            duration: 1500,
            onComplete: () => msg.destroy(),
        });
    }

    private getComboScoreAndAdvance(): { score: number; label: string; color: string } {
        const idx = this.comboCount;
        this.comboCount += 1;
        if (idx < COMBO_SCORES.length) {
            const score = COMBO_SCORES[idx];
            const colors = ['#ffff00', '#ffa500', '#ff6600', '#ff0000', '#ffffff'];
            return { score, label: `+${score}`, color: colors[Math.min(idx, colors.length - 1)] };
        }
        return { score: 0, label: '1-UP', color: '#ffffff' };
    }

    private checkChunkBoundary(): void {
        const marioX = this.mario.x;
        const chunkWidthPx = TILES_PER_CHUNK * TILE_SIZE;
        const marioChunk = Math.floor(marioX / chunkWidthPx);

        if (marioChunk !== this.currentChunkId) {
            this.currentChunkId = marioChunk;
        }

        const chunksAhead = 3;
        for (let i = 1; i <= chunksAhead; i++) {
            const ahead = this.currentChunkId + i;
            if (!this.chunks.has(ahead)) {
                this.loadChunk(ahead);
            }
        }

        this.distanceTraveled = marioX / 1000;
        this.maxDistanceReached = Math.max(this.maxDistanceReached, this.distanceTraveled);

        const mapBottomY = 15 * TILE_SIZE + TILE_SIZE * 2;
        if (this.mario.y > mapBottomY && !this.isDead) {
            this.die();
        }

        this.cameras.main.scrollX = Math.max(0, marioX - VIEWPORT_WIDTH / 3);
    }

    private updateObservationGrid(): void {
        const centerRow = Math.floor(this.mario.y / TILE_SIZE);
        const centerCol = Math.floor(this.mario.x / TILE_SIZE);

        let gridIndex = 0;
        for (let rowOffset = -5; rowOffset <= 5; rowOffset++) {
            for (let colOffset = -5; colOffset <= 5; colOffset++) {
                const tileRow = centerRow + rowOffset;
                const tileCol = centerCol + colOffset;

                if (tileRow >= 0 && tileRow < 15) {
                    const chunkId = Math.floor(tileCol / TILES_PER_CHUNK);
                    const localCol = tileCol - chunkId * TILES_PER_CHUNK;
                    const chunk = this.chunks.get(chunkId);

                    if (chunk && tileRow < chunk.height && localCol >= 0 && localCol < chunk.width) {
                        let tileId = chunk.tiles[tileRow][localCol];
                        if (tileId === TILE_COIN && this.collectedCoinCells.has(`${tileRow}:${tileCol}`)) {
                            tileId = TILE_EMPTY;
                        }
                        this.viewGridTiles[gridIndex].fillColor = TILE_COLORS[tileId] ?? 0x333333;
                    } else {
                        this.viewGridTiles[gridIndex].fillColor = 0x222222;
                    }
                } else {
                    this.viewGridTiles[gridIndex].fillColor = 0x222222;
                }

                gridIndex++;
            }
        }

        const distEl = document.getElementById('distance-display');
        if (distEl) {
            distEl.textContent = `${this.distanceTraveled.toFixed(1)}m`;
        }
    }

    public toggleAutoMode(): void {
        this.autoMode = !this.autoMode;

        const modeDisplay = document.getElementById('mode-display');
        if (modeDisplay) {
            modeDisplay.textContent = this.autoMode ? 'AUTO (AI)' : 'MANUAL';
            modeDisplay.style.color = this.autoMode ? '#00FF00' : '#FFFF00';
        }
        const aiEl = document.getElementById('ai-model-display');
        if (aiEl) aiEl.textContent = this.autoMode ? 'loading...' : '';
    }

    public setSpeed(multiplier: number): void {
        this.gameSpeed = Math.max(1, Math.min(multiplier, 16));
    }

    private sendState(): void {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        if (this.waitingForResetAck) return;

        const now = performance.now();
        if (now - this.lastPhysSendTime < this.PHYS_INTERVAL_MS) return;
        this.lastPhysSendTime = now;

        const statePayload: StatePayload = {
            type: 'state',
            payload: {
                session_id: this.sessionId,
                mario_x: this.mario.x,
                mario_y: this.mario.y,
                mode: this.autoMode ? 'auto' : 'manual',
                coins_collected: this.coinsCollected,
                score: this.score,
                is_dead: this.isDead,
                elapsed_ms: Date.now() - this.startTime,
                max_distance: this.maxDistanceReached,
                action_taken: this.currentAction,
                mario_vx: this.serverVx,
                mario_vy: this.serverVy,
                on_ground: this.serverOnGround,
                mario_form: this.marioForm,
                map_seed: this.mapSeed,
                steps_per_frame: this.gameSpeed,
                stomp_this_frame: this.stompThisFrame,
                powerup_this_frame: this.powerupThisFrame,
                powerup_type: this.powerupTypeThisFrame,
                brick_break_this_frame: this.brickBreakThisFrame,
                cleared_cells: this.clearedCells,
                damage_taken_this_frame: this.damageTakenThisFrame,
            }
        };

        this.ws.send(JSON.stringify(statePayload));
        this.stompThisFrame = false;
        this.powerupThisFrame = false;
        this.powerupTypeThisFrame = undefined;
        this.brickBreakThisFrame = false;
        this.damageTakenThisFrame = false;
    }

    public getMarioPosition(): { x: number; y: number } {
        return { x: this.mario.x, y: this.mario.y };
    }
}

export const GameApplication = Application;
