#include "Stewart.h"

void Stewart::init(int pin1, int pin2, int pin3, int pin4, int pin5, int pin6) {
  Servo1.attach(pin1);
  Servo2.attach(pin2);
  Servo3.attach(pin3);
  Servo4.attach(pin4);
  Servo5.attach(pin5);
  Servo6.attach(pin6);
}


void Stewart::moveSmooth(int pitch, int roll) {
  //pitch negativo -- adelante
  pitch = constrain(pitch, -90, 90);
  roll  = constrain(roll, -90, 90);

  int deltaPitch = map(pitch, 90, -90, -maxTilt, maxTilt);
  int deltaRoll  = map(roll, -90, 90, -maxTilt, maxTilt);

  // 3. Combinamos ambos ejes respetando la polaridad de cada servo de tu plataforma:
  //    MoveFront original:  S1(-), S2(-), S3(-), S4(+), S5(+), S6(+)
  //    TurnRight original:  S1(-), S2(0), S3(+), S4(+), S5(0), S6(-)
  int s1 = constrain(90 - deltaPitch - deltaRoll, 90 - maxTilt, 90 + maxTilt);
  int s2 = constrain(90 - deltaPitch,             90 - maxTilt, 90 + maxTilt);
  int s3 = constrain(90 - deltaPitch + deltaRoll, 90 - maxTilt, 90 + maxTilt);
  int s4 = constrain(90 + deltaPitch + deltaRoll, 90 - maxTilt, 90 + maxTilt);
  int s5 = constrain(90 + deltaPitch,             90 - maxTilt, 90 + maxTilt);
  int s6 = constrain(90 + deltaPitch - deltaRoll, 90 - maxTilt, 90 + maxTilt);

  Servo1.write(s1);
  Servo2.write(s2);
  Servo3.write(s3);
  Servo4.write(s4);
  Servo5.write(s5);
  Servo6.write(s6);
}

void Stewart::movePlatform(int x, int y) {
  if ((x >= 120 && x <= 180) && (y >= 120 && y <= 180))
    Quadrant1();
  else if ((x >= 120 && x <= 180) && (y >= 0 && y <= 60))
    Quadrant2();
  else if ((x >= 0 && x <= 60) && (y >= 0 && y <= 60))
    Quadrant3();
  else if ((x >= 0 && x <= 60) && (y >= 120 && y <= 180))
    Quadrant4();
  else if (x >= 0 && x < 60)
    MoveBack();  
  else if (x > 120 && x <= 180)
    MoveFront();
  else if (y >= 0 && y < 60)
    TurnLeft();  
  else if (y > 120 && y <= 180)
    TurnRight();
  else
    HomePosition();
}

void Stewart::HomePosition() { 
  Servo1.write(90);
  Servo2.write(90);
  Servo3.write(90);
  Servo4.write(90);
  Servo5.write(90);
  Servo6.write(90);
}

void Stewart::DownPosition() {
  Servo1.write(180);  
  Servo2.write(0);
  Servo3.write(180);
  Servo4.write(0);
  Servo5.write(180);   
  Servo6.write(0);
}

void Stewart::UpPosition() {
  Servo1.write(0);
  Servo2.write(180);
  Servo4.write(180);
  Servo3.write(0);
  Servo5.write(0);
  Servo6.write(180);
}

void Stewart::TurnLeft() {
  Servo1.write(135); 
  Servo2.write(90);
  Servo3.write(45);
  Servo4.write(45);
  Servo5.write(90);
  Servo6.write(135);
}

void Stewart::TurnRight() {
  Servo1.write(45); 
  Servo2.write(90);
  Servo3.write(135);
  Servo4.write(135);
  Servo5.write(90);
  Servo6.write(45);
}

void Stewart::MoveBack() { 
  Servo1.write(135); 
  Servo2.write(135);
  Servo3.write(135);
  Servo4.write(45);
  Servo5.write(45);
  Servo6.write(45);
}

void Stewart::MoveFront() {   
  Servo1.write(45); 
  Servo2.write(45);
  Servo3.write(45);
  Servo4.write(135);
  Servo5.write(135);
  Servo6.write(135);
}

void Stewart::TiltBack() { 
  Servo1.write(135);
  Servo2.write(135);
  Servo3.write(45); 
  Servo4.write(135);
  Servo5.write(45);
  Servo6.write(45);
}

void Stewart::RotateRight() {
  Servo1.write(135);
  Servo2.write(135);
  Servo3.write(135);
  Servo4.write(135);
  Servo5.write(135);
  Servo6.write(135);
}

void Stewart::RotateLeft() {
  Servo1.write(45); 
  Servo2.write(45);
  Servo3.write(45);
  Servo4.write(45);
  Servo5.write(45);
  Servo6.write(45);
}

void Stewart::L_R_Rotate() {
  RotateLeft();
  delay(200);
  RotateRight();
}

void Stewart::TiltForward() {  
  Servo1.write(45); 
  Servo2.write(45);
  Servo4.write(45);
  Servo3.write(145);
  Servo5.write(135);
  Servo6.write(135);
}

void Stewart::TiltLeft() {
  Servo1.write(45); 
  Servo2.write(135);
  Servo3.write(45);
  Servo4.write(45);
  Servo5.write(135);
  Servo6.write(135);
}

void Stewart::TiltRight() {
  Servo1.write(135); 
  Servo2.write(45);
  Servo3.write(135);
  Servo4.write(135);
  Servo5.write(45);
  Servo6.write(135);
}

void Stewart::Quadrant1() {
  Servo1.write(45); 
  Servo2.write(45);
  Servo3.write(135);
  Servo4.write(135);
  Servo5.write(135);
  Servo6.write(45); 
}

void Stewart::Quadrant2() {
  Servo1.write(135); 
  Servo2.write(45);
  Servo3.write(45);
  Servo4.write(45);
  Servo5.write(135);
  Servo6.write(135);
}

void Stewart::Quadrant3() {
  Servo1.write(135); 
  Servo2.write(135);
  Servo3.write(45);
  Servo4.write(45);
  Servo5.write(45);
  Servo6.write(135);
}

void Stewart::Quadrant4() {
  Servo1.write(45); 
  Servo2.write(135);
  Servo3.write(135);
  Servo4.write(135);
  Servo5.write(45);
  Servo6.write(45);
}

void Stewart::Square() {
  MoveFront();
  delay(200);
  TurnLeft();
  delay(200);
  MoveBack();
  delay(200);
  TurnRight();
}

void Stewart::Cross() { 
  HomePosition();
  delay(200);
  MoveFront();
  delay(200);
  HomePosition();
  delay(200);
  TurnLeft();
  delay(200);
  HomePosition();
  delay(200);
  MoveBack();
  delay(200);
  HomePosition();
  delay(200);
  TurnRight();
}

void Stewart::Circle() {
  Quadrant1();
  delay(200);
  Quadrant2();
  delay(200);
  Quadrant3();
  delay(200);
  Quadrant4();
  delay(200);
  Quadrant1();
}

void Stewart::TiltRotation() {
  TiltForward();
  delay(200);
  TiltLeft();
  delay(200);
  TiltBack();
  delay(200);
  TiltRight();
  delay(200); 
}

void Stewart::RandomMoves() {
  for (int pos = 0; pos < 180; pos += 10) {
    Servo1.write((int)random(0, 180));
    Servo2.write((int)random(0, 180));
    Servo3.write((int)random(0, 180));
    Servo4.write((int)random(0, 180));
    Servo5.write((int)random(0, 180));
    Servo6.write((int)random(0, 180));
    delay(100);
  }
}

void Stewart::StartupMoves() {
  for (int i = 0; i < 4; i++) {
    Servo1.write((int)random(0, 170));
    Servo2.write((int)random(0, 170));
    Servo3.write((int)random(0, 170));
    Servo4.write((int)random(0, 170));
    Servo5.write((int)random(0, 170));
    Servo6.write((int)random(0, 170));
    delay(DELAY_2);
  }
  HomePosition();
  delay(DELAY_2);
}