/*
 * Turntable controller: Arduino Nano + TMC2208 (standalone, 1/16) + NEMA17
 * Serial/USB is the only interface. No switches, no homing.
 *
 * Wiring:  D2 STEP   D3 DIR   D4 EN (active LOW)
 *
 * Library: AccelStepper (Arduino Library Manager, "AccelStepper" by Mike McCauley)
 *
 * The position at power-up (or whenever the serial port is opened, which resets
 * the Nano) is 0 degrees. Put the platter on its start mark before connecting.
 *
 * Serial protocol: 115200 baud, one command per line (\n or \r\n).
 * Angles are in degrees on the PLATTER (gearing already included).
 *
 *   PING              -> OK PONG
 *   VER               -> OK TURNTABLE 2 SPR <steps per platter rev>
 *   POS?              -> POS <deg>
 *   ZERO              -> OK ZERO          (current position becomes 0)
 *   GOTO <deg>        -> DONE <deg>       (absolute)
 *   STEP <deg>        -> DONE <deg>       (relative, negative allowed)
 *   SPEED <deg/s>     -> OK SPEED <deg/s>
 *   ACCEL <deg/s^2>   -> OK ACCEL <deg/s^2>
 *   SETTLE <ms>       -> OK SETTLE <ms>   (wait after each move before DONE)
 *   EN <0|1>          -> OK EN <0|1>      (0 releases the motor, 1 holds it)
 *   IDLE <ms>         -> OK IDLE <ms>     (release the motor after this long without a move; 0 = never)
 *   STOP              -> decelerates to a stop, then DONE <deg>
 *   Errors            -> ERR <reason>  (BUSY, BAD_ARG, RANGE, UNKNOWN)
 *
 * The motor is energised only while it is needed: it is released IDLE ms (default 10 s)
 * after the last move, and switched on again by the next move. A held motor at full
 * current is what makes a NEMA17 and the driver hot. While released the platter is
 * held by gear friction only; the position count is kept.
 *
 * DONE is sent only when the move is finished AND the settle time has passed,
 * so the host can capture right after receiving it.
 */

#include <AccelStepper.h>

// ---------------- pins ----------------
const uint8_t PIN_STEP = 2;
const uint8_t PIN_DIR  = 3;
const uint8_t PIN_EN   = 4;

// ---------------- mechanics ----------------
const long MOTOR_STEPS_PER_REV = 200;   // 1.8 degree motor
const long MICROSTEPS          = 16;    // MS1 = MS2 = high on the TMC2208
const long MOTOR_GEAR_TEETH    = 30;    // pinion on the motor
const long PLATTER_GEAR_TEETH  = 185;   // internal gear on the rotating bed

// 200 * 16 * 185 / 30 = 19733.33 microsteps per platter revolution (not an integer).
// Targets are always computed from the absolute angle, so the rounding error
// (at most half a microstep = 0.01 deg) never accumulates.
const float STEPS_PER_DEG =
    (float)(MOTOR_STEPS_PER_REV * MICROSTEPS * PLATTER_GEAR_TEETH) /
    ((float)MOTOR_GEAR_TEETH * 360.0f);

// Flip if the platter turns the wrong way.
const bool INVERT_DIR = false;

// ---------------- motion defaults ----------------
float moveDegPerSec   = 15.0;      // gentle: a heavy object won't shake
float accelDegPerSec2 = 30.0;
const float MAX_DEG_PER_SEC  = 60.0;    // caps keep the step rate within what a Nano can generate
const float MAX_DEG_PER_SEC2 = 200.0;
const float MAX_ABS_DEG      = 3600.0;  // 10 revolutions either side of zero
uint16_t settleMs = 400;
uint32_t idleMs = 10000;           // release the motor this long after the last move (0 = hold forever)
const uint32_t MAX_IDLE_MS = 3600000UL;

AccelStepper stepper(AccelStepper::DRIVER, PIN_STEP, PIN_DIR);

bool moving   = false;
bool settling = false;
bool stopRequested = false;
float targetDeg = 0.0f;            // where the platter is meant to be (absolute)
unsigned long settleStart = 0;
bool held = true;                  // motor coils energised
unsigned long lastActive = 0;      // millis() of the last move or hold command

// ---------------- helpers ----------------
inline long  degToSteps(float d) { return lroundf(d * STEPS_PER_DEG); }
inline float stepsToDeg(long s)  { return (float)s / STEPS_PER_DEG; }
inline float degToSps(float d)   { return d * STEPS_PER_DEG; }

bool busy() { return moving || settling; }

void holdOn() {
  lastActive = millis();
  if (held) return;
  stepper.enableOutputs();
  held = true;
  delay(20);                       // let the driver's current regulation settle before the first step
}

void holdOff() {
  stepper.disableOutputs();
  held = false;
}

void applyMoveSettings() {
  stepper.setMaxSpeed(degToSps(moveDegPerSec));
  stepper.setAcceleration(degToSps(accelDegPerSec2));
}

void printDone() {
  Serial.print(F("DONE "));
  Serial.println(targetDeg, 3);
}

void startMove(float newTargetDeg) {
  targetDeg = newTargetDeg;
  stopRequested = false;
  applyMoveSettings();
  holdOn();
  stepper.moveTo(degToSteps(targetDeg));
  moving = true;
}

// ---------------- command handling ----------------
void handleCommand(char *line) {
  for (char *p = line; *p; ++p) *p = toupper(*p);
  char *cmd = strtok(line, " \t");
  if (!cmd) return;
  char *arg = strtok(NULL, " \t");
  bool hasArg = (arg != NULL);
  float val = hasArg ? atof(arg) : 0.0f;

  if (!strcmp(cmd, "PING")) { Serial.println(F("OK PONG")); return; }
  if (!strcmp(cmd, "VER")) {
    Serial.print(F("OK TURNTABLE 2 SPR "));
    Serial.println(STEPS_PER_DEG * 360.0f, 2);
    return;
  }
  if (!strcmp(cmd, "POS?")) {
    Serial.print(F("POS "));
    Serial.println(stepsToDeg(stepper.currentPosition()), 3);
    return;
  }
  if (!strcmp(cmd, "STOP")) {
    if (moving) { stopRequested = true; stepper.stop(); }   // DONE follows once it halts
    else Serial.println(F("OK"));
    return;
  }

  if (busy()) { Serial.println(F("ERR BUSY")); return; }

  if (!strcmp(cmd, "ZERO")) {
    stepper.setCurrentPosition(0);
    targetDeg = 0.0f;
    Serial.println(F("OK ZERO"));
    return;
  }
  if (!strcmp(cmd, "GOTO")) {
    if (!hasArg) { Serial.println(F("ERR BAD_ARG")); return; }
    if (fabsf(val) > MAX_ABS_DEG) { Serial.println(F("ERR RANGE")); return; }
    startMove(val);
    return;
  }
  if (!strcmp(cmd, "STEP")) {
    if (!hasArg) { Serial.println(F("ERR BAD_ARG")); return; }
    float t = targetDeg + val;
    if (fabsf(t) > MAX_ABS_DEG) { Serial.println(F("ERR RANGE")); return; }
    startMove(t);
    return;
  }
  if (!strcmp(cmd, "SPEED")) {
    if (!hasArg || val <= 0.0f || val > MAX_DEG_PER_SEC) { Serial.println(F("ERR BAD_ARG")); return; }
    moveDegPerSec = val;
    applyMoveSettings();
    Serial.print(F("OK SPEED ")); Serial.println(val, 2);
    return;
  }
  if (!strcmp(cmd, "ACCEL")) {
    if (!hasArg || val <= 0.0f || val > MAX_DEG_PER_SEC2) { Serial.println(F("ERR BAD_ARG")); return; }
    accelDegPerSec2 = val;
    applyMoveSettings();
    Serial.print(F("OK ACCEL ")); Serial.println(val, 2);
    return;
  }
  if (!strcmp(cmd, "SETTLE")) {
    if (!hasArg || val < 0.0f || val > 10000.0f) { Serial.println(F("ERR BAD_ARG")); return; }
    settleMs = (uint16_t)val;
    Serial.print(F("OK SETTLE ")); Serial.println(settleMs);
    return;
  }
  if (!strcmp(cmd, "EN")) {
    if (!hasArg) { Serial.println(F("ERR BAD_ARG")); return; }
    if (val >= 0.5f) holdOn(); else holdOff();
    Serial.print(F("OK EN ")); Serial.println(val >= 0.5f ? 1 : 0);
    return;
  }
  if (!strcmp(cmd, "IDLE")) {
    if (!hasArg || val < 0.0f || val > (float)MAX_IDLE_MS) { Serial.println(F("ERR BAD_ARG")); return; }
    idleMs = (uint32_t)val;
    lastActive = millis();
    Serial.print(F("OK IDLE ")); Serial.println(idleMs);
    return;
  }
  Serial.println(F("ERR UNKNOWN"));
}

void readSerial() {
  static char buf[40];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (n) { buf[n] = 0; n = 0; handleCommand(buf); }
    } else if (n < sizeof(buf) - 1) {
      buf[n++] = c;
    } else {
      n = 0;                                    // overlong line: drop it
      Serial.println(F("ERR BAD_ARG"));
    }
  }
}

// ---------------- Arduino entry points ----------------
void setup() {
  stepper.setEnablePin(PIN_EN);
  stepper.setPinsInverted(INVERT_DIR, false, true);   // enable is active LOW
  stepper.setMinPulseWidth(3);
  applyMoveSettings();
  stepper.enableOutputs();                            // held at power-up, released after IDLE ms
  lastActive = millis();

  Serial.begin(115200);
  Serial.print(F("READY TURNTABLE SPR "));
  Serial.println(STEPS_PER_DEG * 360.0f, 2);
}

void loop() {
  readSerial();

  if (moving) {
    stepper.run();
    if (stepper.distanceToGo() == 0) {
      moving = false;
      settling = true;
      settleStart = millis();
      if (stopRequested) {                          // stopped early: trust the real position
        targetDeg = stepsToDeg(stepper.currentPosition());
        stopRequested = false;
      }
    }
  } else if (settling && (millis() - settleStart) >= settleMs) {
    settling = false;
    lastActive = millis();
    printDone();
  } else if (held && idleMs > 0 && (millis() - lastActive) >= idleMs) {
    holdOff();                                      // idle: stop heating the motor and the driver
  }
}
