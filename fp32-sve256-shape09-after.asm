
dnnl_dump_cpu_jit_uni_dw_conv_fwd_kernel_f32_t.0.bin:     file format binary


Disassembly of section .data:

0000000000000000 <.data>:
   0:	stp	x29, x30, [sp, #-16]!
   4:	mov	x29, sp
   8:	sub	sp, sp, #0x90
   c:	mov	x9, sp
  10:	st4	{v8.d-v11.d}[0], [x9], #32
  14:	st4	{v12.d-v15.d}[0], [x9], #32
  18:	stp	x19, x20, [x9], #16
  1c:	stp	x21, x22, [x9], #16
  20:	stp	x23, x24, [x9], #16
  24:	stp	x25, x26, [x9], #16
  28:	stp	x27, x28, [x9], #16
  2c:	ptrue	p0.b
  30:	pfalse	p10.b
  34:	ptrue	p14.b, vl16
  38:	not	p14.b, p0/z, p14.b
  3c:	ldr	w11, [x0, #456]
  40:	tbz	w11, #0, 0x774
  44:	ldr	x1, [x0]
  48:	mov	x23, #0x4b00                	// #19200
  4c:	add	x2, x1, x23
  50:	mov	x23, #0x4b00                	// #19200
  54:	add	x3, x2, x23
  58:	mov	x23, #0x4b00                	// #19200
  5c:	add	x4, x3, x23
  60:	mov	x23, #0x4b00                	// #19200
  64:	add	x5, x4, x23
  68:	ldr	x6, [x0, #8]
  6c:	mov	x23, #0x4b00                	// #19200
  70:	add	x7, x6, x23
  74:	mov	x23, #0x4b00                	// #19200
  78:	add	x8, x7, x23
  7c:	ldr	x17, [x0, #16]
  80:	mov	x12, #0x20                  	// #32
  84:	mov	x13, #0x40                  	// #64
  88:	mov	x14, #0x60                  	// #96
  8c:	mov	x15, #0x80                  	// #128
  90:	mov	x11, #0x4                   	// #4
  94:	mov	x19, x17
  98:	ld1w	{z0.s}, p0/z, [x19]
  9c:	ld1w	{z1.s}, p0/z, [x19, #1, mul vl]
  a0:	ld1w	{z2.s}, p0/z, [x19, #2, mul vl]
  a4:	ld1w	{z3.s}, p0/z, [x19, #3, mul vl]
  a8:	ld1w	{z4.s}, p0/z, [x19, #4, mul vl]
  ac:	ld1w	{z5.s}, p0/z, [x19, #5, mul vl]
  b0:	ld1w	{z6.s}, p0/z, [x19, #6, mul vl]
  b4:	ld1w	{z7.s}, p0/z, [x19, #7, mul vl]
  b8:	add	x28, x19, #0x100
  bc:	ld1w	{z8.s}, p0/z, [x28]
  c0:	mov	z9.s, #0
  c4:	mov	z10.s, #0
  c8:	mov	z11.s, #0
  cc:	mov	z12.s, #0
  d0:	mov	z13.s, #0
  d4:	mov	z14.s, #0
  d8:	mov	z15.s, #0
  dc:	mov	z16.s, #0
  e0:	mov	z17.s, #0
  e4:	ld1w	{z19.s}, p0/z, [x1]
  e8:	ld1w	{z20.s}, p0/z, [x1, x12, lsl #2]
  ec:	ld1w	{z21.s}, p0/z, [x1, x13, lsl #2]
  f0:	ld1w	{z22.s}, p0/z, [x1, x14, lsl #2]
  f4:	fmla	z10.s, p0/m, z19.s, z0.s
  f8:	fmla	z11.s, p0/m, z20.s, z0.s
  fc:	fmla	z9.s, p0/m, z19.s, z1.s
 100:	fmla	z10.s, p0/m, z20.s, z1.s
 104:	fmla	z11.s, p0/m, z21.s, z1.s
 108:	fmla	z9.s, p0/m, z20.s, z2.s
 10c:	fmla	z10.s, p0/m, z21.s, z2.s
 110:	fmla	z11.s, p0/m, z22.s, z2.s
 114:	ld1w	{z19.s}, p0/z, [x2]
 118:	ld1w	{z20.s}, p0/z, [x2, x12, lsl #2]
 11c:	ld1w	{z21.s}, p0/z, [x2, x13, lsl #2]
 120:	ld1w	{z22.s}, p0/z, [x2, x14, lsl #2]
 124:	fmla	z10.s, p0/m, z19.s, z3.s
 128:	fmla	z11.s, p0/m, z20.s, z3.s
 12c:	fmla	z9.s, p0/m, z19.s, z4.s
 130:	fmla	z10.s, p0/m, z20.s, z4.s
 134:	fmla	z11.s, p0/m, z21.s, z4.s
 138:	fmla	z9.s, p0/m, z20.s, z5.s
 13c:	fmla	z10.s, p0/m, z21.s, z5.s
 140:	fmla	z11.s, p0/m, z22.s, z5.s
 144:	fmla	z13.s, p0/m, z19.s, z0.s
 148:	fmla	z14.s, p0/m, z20.s, z0.s
 14c:	fmla	z12.s, p0/m, z19.s, z1.s
 150:	fmla	z13.s, p0/m, z20.s, z1.s
 154:	fmla	z14.s, p0/m, z21.s, z1.s
 158:	fmla	z12.s, p0/m, z20.s, z2.s
 15c:	fmla	z13.s, p0/m, z21.s, z2.s
 160:	fmla	z14.s, p0/m, z22.s, z2.s
 164:	ld1w	{z19.s}, p0/z, [x3]
 168:	ld1w	{z20.s}, p0/z, [x3, x12, lsl #2]
 16c:	ld1w	{z21.s}, p0/z, [x3, x13, lsl #2]
 170:	ld1w	{z22.s}, p0/z, [x3, x14, lsl #2]
 174:	fmla	z10.s, p0/m, z19.s, z6.s
 178:	fmla	z11.s, p0/m, z20.s, z6.s
 17c:	fmla	z9.s, p0/m, z19.s, z7.s
 180:	fmla	z10.s, p0/m, z20.s, z7.s
 184:	fmla	z11.s, p0/m, z21.s, z7.s
 188:	fmla	z9.s, p0/m, z20.s, z8.s
 18c:	fmla	z10.s, p0/m, z21.s, z8.s
 190:	fmla	z11.s, p0/m, z22.s, z8.s
 194:	fmla	z13.s, p0/m, z19.s, z3.s
 198:	fmla	z14.s, p0/m, z20.s, z3.s
 19c:	fmla	z12.s, p0/m, z19.s, z4.s
 1a0:	fmla	z13.s, p0/m, z20.s, z4.s
 1a4:	fmla	z14.s, p0/m, z21.s, z4.s
 1a8:	fmla	z12.s, p0/m, z20.s, z5.s
 1ac:	fmla	z13.s, p0/m, z21.s, z5.s
 1b0:	fmla	z14.s, p0/m, z22.s, z5.s
 1b4:	fmla	z16.s, p0/m, z19.s, z0.s
 1b8:	fmla	z17.s, p0/m, z20.s, z0.s
 1bc:	fmla	z15.s, p0/m, z19.s, z1.s
 1c0:	fmla	z16.s, p0/m, z20.s, z1.s
 1c4:	fmla	z17.s, p0/m, z21.s, z1.s
 1c8:	fmla	z15.s, p0/m, z20.s, z2.s
 1cc:	fmla	z16.s, p0/m, z21.s, z2.s
 1d0:	fmla	z17.s, p0/m, z22.s, z2.s
 1d4:	ld1w	{z19.s}, p0/z, [x4]
 1d8:	ld1w	{z20.s}, p0/z, [x4, x12, lsl #2]
 1dc:	ld1w	{z21.s}, p0/z, [x4, x13, lsl #2]
 1e0:	ld1w	{z22.s}, p0/z, [x4, x14, lsl #2]
 1e4:	fmla	z13.s, p0/m, z19.s, z6.s
 1e8:	fmla	z14.s, p0/m, z20.s, z6.s
 1ec:	fmla	z12.s, p0/m, z19.s, z7.s
 1f0:	fmla	z13.s, p0/m, z20.s, z7.s
 1f4:	fmla	z14.s, p0/m, z21.s, z7.s
 1f8:	fmla	z12.s, p0/m, z20.s, z8.s
 1fc:	fmla	z13.s, p0/m, z21.s, z8.s
 200:	fmla	z14.s, p0/m, z22.s, z8.s
 204:	fmla	z16.s, p0/m, z19.s, z3.s
 208:	fmla	z17.s, p0/m, z20.s, z3.s
 20c:	fmla	z15.s, p0/m, z19.s, z4.s
 210:	fmla	z16.s, p0/m, z20.s, z4.s
 214:	fmla	z17.s, p0/m, z21.s, z4.s
 218:	fmla	z15.s, p0/m, z20.s, z5.s
 21c:	fmla	z16.s, p0/m, z21.s, z5.s
 220:	fmla	z17.s, p0/m, z22.s, z5.s
 224:	ld1w	{z19.s}, p0/z, [x5]
 228:	ld1w	{z20.s}, p0/z, [x5, x12, lsl #2]
 22c:	ld1w	{z21.s}, p0/z, [x5, x13, lsl #2]
 230:	ld1w	{z22.s}, p0/z, [x5, x14, lsl #2]
 234:	fmla	z16.s, p0/m, z19.s, z6.s
 238:	fmla	z17.s, p0/m, z20.s, z6.s
 23c:	fmla	z15.s, p0/m, z19.s, z7.s
 240:	fmla	z16.s, p0/m, z20.s, z7.s
 244:	fmla	z17.s, p0/m, z21.s, z7.s
 248:	fmla	z15.s, p0/m, z20.s, z8.s
 24c:	fmla	z16.s, p0/m, z21.s, z8.s
 250:	fmla	z17.s, p0/m, z22.s, z8.s
 254:	st1w	{z9.s}, p0, [x6]
 258:	st1w	{z10.s}, p0, [x6, x12, lsl #2]
 25c:	st1w	{z11.s}, p0, [x6, x13, lsl #2]
 260:	st1w	{z12.s}, p0, [x7]
 264:	st1w	{z13.s}, p0, [x7, x12, lsl #2]
 268:	st1w	{z14.s}, p0, [x7, x13, lsl #2]
 26c:	st1w	{z15.s}, p0, [x8]
 270:	st1w	{z16.s}, p0, [x8, x12, lsl #2]
 274:	st1w	{z17.s}, p0, [x8, x13, lsl #2]
 278:	add	x1, x1, #0x20
 27c:	add	x2, x2, #0x20
 280:	add	x3, x3, #0x20
 284:	add	x4, x4, #0x20
 288:	add	x5, x5, #0x20
 28c:	add	x6, x6, #0x20
 290:	add	x7, x7, #0x20
 294:	add	x8, x8, #0x20
 298:	add	x19, x19, #0x120
 29c:	subs	x11, x11, #0x1
 2a0:	b.ne	0x98  // b.any
 2a4:	add	x1, x1, #0x80
 2a8:	add	x2, x2, #0x80
 2ac:	add	x3, x3, #0x80
 2b0:	add	x4, x4, #0x80
 2b4:	add	x5, x5, #0x80
 2b8:	add	x6, x6, #0x100
 2bc:	add	x7, x7, #0x100
 2c0:	add	x8, x8, #0x100
 2c4:	mov	x9, #0x30                  	// #48
 2c8:	mov	x11, #0x4                   	// #4
 2cc:	mov	x19, x17
 2d0:	ld1w	{z0.s}, p0/z, [x19]
 2d4:	ld1w	{z1.s}, p0/z, [x19, #1, mul vl]
 2d8:	ld1w	{z2.s}, p0/z, [x19, #2, mul vl]
 2dc:	ld1w	{z3.s}, p0/z, [x19, #3, mul vl]
 2e0:	ld1w	{z4.s}, p0/z, [x19, #4, mul vl]
 2e4:	ld1w	{z5.s}, p0/z, [x19, #5, mul vl]
 2e8:	ld1w	{z6.s}, p0/z, [x19, #6, mul vl]
 2ec:	ld1w	{z7.s}, p0/z, [x19, #7, mul vl]
 2f0:	add	x28, x19, #0x100
 2f4:	ld1w	{z8.s}, p0/z, [x28]
 2f8:	mov	z9.s, #0
 2fc:	mov	z10.s, #0
 300:	mov	z11.s, #0
 304:	mov	z12.s, #0
 308:	mov	z13.s, #0
 30c:	mov	z14.s, #0
 310:	mov	z15.s, #0
 314:	mov	z16.s, #0
 318:	mov	z17.s, #0
 31c:	ld1w	{z18.s}, p0/z, [x1]
 320:	ld1w	{z19.s}, p0/z, [x1, x12, lsl #2]
 324:	ld1w	{z20.s}, p0/z, [x1, x13, lsl #2]
 328:	ld1w	{z21.s}, p0/z, [x1, x14, lsl #2]
 32c:	ld1w	{z22.s}, p0/z, [x1, x15, lsl #2]
 330:	fmla	z9.s, p0/m, z18.s, z0.s
 334:	fmla	z10.s, p0/m, z19.s, z0.s
 338:	fmla	z11.s, p0/m, z20.s, z0.s
 33c:	fmla	z9.s, p0/m, z19.s, z1.s
 340:	fmla	z10.s, p0/m, z20.s, z1.s
 344:	fmla	z11.s, p0/m, z21.s, z1.s
 348:	fmla	z9.s, p0/m, z20.s, z2.s
 34c:	fmla	z10.s, p0/m, z21.s, z2.s
 350:	fmla	z11.s, p0/m, z22.s, z2.s
 354:	ld1w	{z18.s}, p0/z, [x2]
 358:	ld1w	{z19.s}, p0/z, [x2, x12, lsl #2]
 35c:	ld1w	{z20.s}, p0/z, [x2, x13, lsl #2]
 360:	ld1w	{z21.s}, p0/z, [x2, x14, lsl #2]
 364:	ld1w	{z22.s}, p0/z, [x2, x15, lsl #2]
 368:	fmla	z9.s, p0/m, z18.s, z3.s
 36c:	fmla	z10.s, p0/m, z19.s, z3.s
 370:	fmla	z11.s, p0/m, z20.s, z3.s
 374:	fmla	z9.s, p0/m, z19.s, z4.s
 378:	fmla	z10.s, p0/m, z20.s, z4.s
 37c:	fmla	z11.s, p0/m, z21.s, z4.s
 380:	fmla	z9.s, p0/m, z20.s, z5.s
 384:	fmla	z10.s, p0/m, z21.s, z5.s
 388:	fmla	z11.s, p0/m, z22.s, z5.s
 38c:	fmla	z12.s, p0/m, z18.s, z0.s
 390:	fmla	z13.s, p0/m, z19.s, z0.s
 394:	fmla	z14.s, p0/m, z20.s, z0.s
 398:	fmla	z12.s, p0/m, z19.s, z1.s
 39c:	fmla	z13.s, p0/m, z20.s, z1.s
 3a0:	fmla	z14.s, p0/m, z21.s, z1.s
 3a4:	fmla	z12.s, p0/m, z20.s, z2.s
 3a8:	fmla	z13.s, p0/m, z21.s, z2.s
 3ac:	fmla	z14.s, p0/m, z22.s, z2.s
 3b0:	ld1w	{z18.s}, p0/z, [x3]
 3b4:	ld1w	{z19.s}, p0/z, [x3, x12, lsl #2]
 3b8:	ld1w	{z20.s}, p0/z, [x3, x13, lsl #2]
 3bc:	ld1w	{z21.s}, p0/z, [x3, x14, lsl #2]
 3c0:	ld1w	{z22.s}, p0/z, [x3, x15, lsl #2]
 3c4:	fmla	z9.s, p0/m, z18.s, z6.s
 3c8:	fmla	z10.s, p0/m, z19.s, z6.s
 3cc:	fmla	z11.s, p0/m, z20.s, z6.s
 3d0:	fmla	z9.s, p0/m, z19.s, z7.s
 3d4:	fmla	z10.s, p0/m, z20.s, z7.s
 3d8:	fmla	z11.s, p0/m, z21.s, z7.s
 3dc:	fmla	z9.s, p0/m, z20.s, z8.s
 3e0:	fmla	z10.s, p0/m, z21.s, z8.s
 3e4:	fmla	z11.s, p0/m, z22.s, z8.s
 3e8:	fmla	z12.s, p0/m, z18.s, z3.s
 3ec:	fmla	z13.s, p0/m, z19.s, z3.s
 3f0:	fmla	z14.s, p0/m, z20.s, z3.s
 3f4:	fmla	z12.s, p0/m, z19.s, z4.s
 3f8:	fmla	z13.s, p0/m, z20.s, z4.s
 3fc:	fmla	z14.s, p0/m, z21.s, z4.s
 400:	fmla	z12.s, p0/m, z20.s, z5.s
 404:	fmla	z13.s, p0/m, z21.s, z5.s
 408:	fmla	z14.s, p0/m, z22.s, z5.s
 40c:	fmla	z15.s, p0/m, z18.s, z0.s
 410:	fmla	z16.s, p0/m, z19.s, z0.s
 414:	fmla	z17.s, p0/m, z20.s, z0.s
 418:	fmla	z15.s, p0/m, z19.s, z1.s
 41c:	fmla	z16.s, p0/m, z20.s, z1.s
 420:	fmla	z17.s, p0/m, z21.s, z1.s
 424:	fmla	z15.s, p0/m, z20.s, z2.s
 428:	fmla	z16.s, p0/m, z21.s, z2.s
 42c:	fmla	z17.s, p0/m, z22.s, z2.s
 430:	ld1w	{z18.s}, p0/z, [x4]
 434:	ld1w	{z19.s}, p0/z, [x4, x12, lsl #2]
 438:	ld1w	{z20.s}, p0/z, [x4, x13, lsl #2]
 43c:	ld1w	{z21.s}, p0/z, [x4, x14, lsl #2]
 440:	ld1w	{z22.s}, p0/z, [x4, x15, lsl #2]
 444:	fmla	z12.s, p0/m, z18.s, z6.s
 448:	fmla	z13.s, p0/m, z19.s, z6.s
 44c:	fmla	z14.s, p0/m, z20.s, z6.s
 450:	fmla	z12.s, p0/m, z19.s, z7.s
 454:	fmla	z13.s, p0/m, z20.s, z7.s
 458:	fmla	z14.s, p0/m, z21.s, z7.s
 45c:	fmla	z12.s, p0/m, z20.s, z8.s
 460:	fmla	z13.s, p0/m, z21.s, z8.s
 464:	fmla	z14.s, p0/m, z22.s, z8.s
 468:	fmla	z15.s, p0/m, z18.s, z3.s
 46c:	fmla	z16.s, p0/m, z19.s, z3.s
 470:	fmla	z17.s, p0/m, z20.s, z3.s
 474:	fmla	z15.s, p0/m, z19.s, z4.s
 478:	fmla	z16.s, p0/m, z20.s, z4.s
 47c:	fmla	z17.s, p0/m, z21.s, z4.s
 480:	fmla	z15.s, p0/m, z20.s, z5.s
 484:	fmla	z16.s, p0/m, z21.s, z5.s
 488:	fmla	z17.s, p0/m, z22.s, z5.s
 48c:	ld1w	{z18.s}, p0/z, [x5]
 490:	ld1w	{z19.s}, p0/z, [x5, x12, lsl #2]
 494:	ld1w	{z20.s}, p0/z, [x5, x13, lsl #2]
 498:	ld1w	{z21.s}, p0/z, [x5, x14, lsl #2]
 49c:	ld1w	{z22.s}, p0/z, [x5, x15, lsl #2]
 4a0:	fmla	z15.s, p0/m, z18.s, z6.s
 4a4:	fmla	z16.s, p0/m, z19.s, z6.s
 4a8:	fmla	z17.s, p0/m, z20.s, z6.s
 4ac:	fmla	z15.s, p0/m, z19.s, z7.s
 4b0:	fmla	z16.s, p0/m, z20.s, z7.s
 4b4:	fmla	z17.s, p0/m, z21.s, z7.s
 4b8:	fmla	z15.s, p0/m, z20.s, z8.s
 4bc:	fmla	z16.s, p0/m, z21.s, z8.s
 4c0:	fmla	z17.s, p0/m, z22.s, z8.s
 4c4:	st1w	{z9.s}, p0, [x6]
 4c8:	st1w	{z10.s}, p0, [x6, x12, lsl #2]
 4cc:	st1w	{z11.s}, p0, [x6, x13, lsl #2]
 4d0:	st1w	{z12.s}, p0, [x7]
 4d4:	st1w	{z13.s}, p0, [x7, x12, lsl #2]
 4d8:	st1w	{z14.s}, p0, [x7, x13, lsl #2]
 4dc:	st1w	{z15.s}, p0, [x8]
 4e0:	st1w	{z16.s}, p0, [x8, x12, lsl #2]
 4e4:	st1w	{z17.s}, p0, [x8, x13, lsl #2]
 4e8:	add	x1, x1, #0x20
 4ec:	add	x2, x2, #0x20
 4f0:	add	x3, x3, #0x20
 4f4:	add	x4, x4, #0x20
 4f8:	add	x5, x5, #0x20
 4fc:	add	x6, x6, #0x20
 500:	add	x7, x7, #0x20
 504:	add	x8, x8, #0x20
 508:	add	x19, x19, #0x120
 50c:	subs	x11, x11, #0x1
 510:	b.ne	0x2d0  // b.any
 514:	add	x1, x1, #0x100
 518:	add	x2, x2, #0x100
 51c:	add	x3, x3, #0x100
 520:	add	x4, x4, #0x100
 524:	add	x5, x5, #0x100
 528:	add	x6, x6, #0x100
 52c:	add	x7, x7, #0x100
 530:	add	x8, x8, #0x100
 534:	subs	x9, x9, #0x1
 538:	b.ne	0x2c8  // b.any
 53c:	mov	x11, #0x4                   	// #4
 540:	mov	x19, x17
 544:	ld1w	{z0.s}, p0/z, [x19]
 548:	ld1w	{z1.s}, p0/z, [x19, #1, mul vl]
 54c:	ld1w	{z2.s}, p0/z, [x19, #2, mul vl]
 550:	ld1w	{z3.s}, p0/z, [x19, #3, mul vl]
 554:	ld1w	{z4.s}, p0/z, [x19, #4, mul vl]
 558:	ld1w	{z5.s}, p0/z, [x19, #5, mul vl]
 55c:	ld1w	{z6.s}, p0/z, [x19, #6, mul vl]
 560:	ld1w	{z7.s}, p0/z, [x19, #7, mul vl]
 564:	add	x28, x19, #0x100
 568:	ld1w	{z8.s}, p0/z, [x28]
 56c:	mov	z9.s, #0
 570:	mov	z10.s, #0
 574:	mov	z11.s, #0
 578:	mov	z12.s, #0
 57c:	mov	z13.s, #0
 580:	mov	z14.s, #0
 584:	mov	z15.s, #0
 588:	mov	z16.s, #0
 58c:	mov	z17.s, #0
 590:	ld1w	{z18.s}, p0/z, [x1]
 594:	ld1w	{z19.s}, p0/z, [x1, x12, lsl #2]
 598:	ld1w	{z20.s}, p0/z, [x1, x13, lsl #2]
 59c:	ld1w	{z21.s}, p0/z, [x1, x14, lsl #2]
 5a0:	fmla	z9.s, p0/m, z18.s, z0.s
 5a4:	fmla	z10.s, p0/m, z19.s, z0.s
 5a8:	fmla	z11.s, p0/m, z20.s, z0.s
 5ac:	fmla	z9.s, p0/m, z19.s, z1.s
 5b0:	fmla	z10.s, p0/m, z20.s, z1.s
 5b4:	fmla	z11.s, p0/m, z21.s, z1.s
 5b8:	fmla	z9.s, p0/m, z20.s, z2.s
 5bc:	fmla	z10.s, p0/m, z21.s, z2.s
 5c0:	ld1w	{z18.s}, p0/z, [x2]
 5c4:	ld1w	{z19.s}, p0/z, [x2, x12, lsl #2]
 5c8:	ld1w	{z20.s}, p0/z, [x2, x13, lsl #2]
 5cc:	ld1w	{z21.s}, p0/z, [x2, x14, lsl #2]
 5d0:	fmla	z9.s, p0/m, z18.s, z3.s
 5d4:	fmla	z10.s, p0/m, z19.s, z3.s
 5d8:	fmla	z11.s, p0/m, z20.s, z3.s
 5dc:	fmla	z9.s, p0/m, z19.s, z4.s
 5e0:	fmla	z10.s, p0/m, z20.s, z4.s
 5e4:	fmla	z11.s, p0/m, z21.s, z4.s
 5e8:	fmla	z9.s, p0/m, z20.s, z5.s
 5ec:	fmla	z10.s, p0/m, z21.s, z5.s
 5f0:	fmla	z12.s, p0/m, z18.s, z0.s
 5f4:	fmla	z13.s, p0/m, z19.s, z0.s
 5f8:	fmla	z14.s, p0/m, z20.s, z0.s
 5fc:	fmla	z12.s, p0/m, z19.s, z1.s
 600:	fmla	z13.s, p0/m, z20.s, z1.s
 604:	fmla	z14.s, p0/m, z21.s, z1.s
 608:	fmla	z12.s, p0/m, z20.s, z2.s
 60c:	fmla	z13.s, p0/m, z21.s, z2.s
 610:	ld1w	{z18.s}, p0/z, [x3]
 614:	ld1w	{z19.s}, p0/z, [x3, x12, lsl #2]
 618:	ld1w	{z20.s}, p0/z, [x3, x13, lsl #2]
 61c:	ld1w	{z21.s}, p0/z, [x3, x14, lsl #2]
 620:	fmla	z9.s, p0/m, z18.s, z6.s
 624:	fmla	z10.s, p0/m, z19.s, z6.s
 628:	fmla	z11.s, p0/m, z20.s, z6.s
 62c:	fmla	z9.s, p0/m, z19.s, z7.s
 630:	fmla	z10.s, p0/m, z20.s, z7.s
 634:	fmla	z11.s, p0/m, z21.s, z7.s
 638:	fmla	z9.s, p0/m, z20.s, z8.s
 63c:	fmla	z10.s, p0/m, z21.s, z8.s
 640:	fmla	z12.s, p0/m, z18.s, z3.s
 644:	fmla	z13.s, p0/m, z19.s, z3.s
 648:	fmla	z14.s, p0/m, z20.s, z3.s
 64c:	fmla	z12.s, p0/m, z19.s, z4.s
 650:	fmla	z13.s, p0/m, z20.s, z4.s
 654:	fmla	z14.s, p0/m, z21.s, z4.s
 658:	fmla	z12.s, p0/m, z20.s, z5.s
 65c:	fmla	z13.s, p0/m, z21.s, z5.s
 660:	fmla	z15.s, p0/m, z18.s, z0.s
 664:	fmla	z16.s, p0/m, z19.s, z0.s
 668:	fmla	z17.s, p0/m, z20.s, z0.s
 66c:	fmla	z15.s, p0/m, z19.s, z1.s
 670:	fmla	z16.s, p0/m, z20.s, z1.s
 674:	fmla	z17.s, p0/m, z21.s, z1.s
 678:	fmla	z15.s, p0/m, z20.s, z2.s
 67c:	fmla	z16.s, p0/m, z21.s, z2.s
 680:	ld1w	{z18.s}, p0/z, [x4]
 684:	ld1w	{z19.s}, p0/z, [x4, x12, lsl #2]
 688:	ld1w	{z20.s}, p0/z, [x4, x13, lsl #2]
 68c:	ld1w	{z21.s}, p0/z, [x4, x14, lsl #2]
 690:	fmla	z12.s, p0/m, z18.s, z6.s
 694:	fmla	z13.s, p0/m, z19.s, z6.s
 698:	fmla	z14.s, p0/m, z20.s, z6.s
 69c:	fmla	z12.s, p0/m, z19.s, z7.s
 6a0:	fmla	z13.s, p0/m, z20.s, z7.s
 6a4:	fmla	z14.s, p0/m, z21.s, z7.s
 6a8:	fmla	z12.s, p0/m, z20.s, z8.s
 6ac:	fmla	z13.s, p0/m, z21.s, z8.s
 6b0:	fmla	z15.s, p0/m, z18.s, z3.s
 6b4:	fmla	z16.s, p0/m, z19.s, z3.s
 6b8:	fmla	z17.s, p0/m, z20.s, z3.s
 6bc:	fmla	z15.s, p0/m, z19.s, z4.s
 6c0:	fmla	z16.s, p0/m, z20.s, z4.s
 6c4:	fmla	z17.s, p0/m, z21.s, z4.s
 6c8:	fmla	z15.s, p0/m, z20.s, z5.s
 6cc:	fmla	z16.s, p0/m, z21.s, z5.s
 6d0:	ld1w	{z18.s}, p0/z, [x5]
 6d4:	ld1w	{z19.s}, p0/z, [x5, x12, lsl #2]
 6d8:	ld1w	{z20.s}, p0/z, [x5, x13, lsl #2]
 6dc:	ld1w	{z21.s}, p0/z, [x5, x14, lsl #2]
 6e0:	fmla	z15.s, p0/m, z18.s, z6.s
 6e4:	fmla	z16.s, p0/m, z19.s, z6.s
 6e8:	fmla	z17.s, p0/m, z20.s, z6.s
 6ec:	fmla	z15.s, p0/m, z19.s, z7.s
 6f0:	fmla	z16.s, p0/m, z20.s, z7.s
 6f4:	fmla	z17.s, p0/m, z21.s, z7.s
 6f8:	fmla	z15.s, p0/m, z20.s, z8.s
 6fc:	fmla	z16.s, p0/m, z21.s, z8.s
 700:	st1w	{z9.s}, p0, [x6]
 704:	st1w	{z10.s}, p0, [x6, x12, lsl #2]
 708:	st1w	{z11.s}, p0, [x6, x13, lsl #2]
 70c:	st1w	{z12.s}, p0, [x7]
 710:	st1w	{z13.s}, p0, [x7, x12, lsl #2]
 714:	st1w	{z14.s}, p0, [x7, x13, lsl #2]
 718:	st1w	{z15.s}, p0, [x8]
 71c:	st1w	{z16.s}, p0, [x8, x12, lsl #2]
 720:	st1w	{z17.s}, p0, [x8, x13, lsl #2]
 724:	add	x1, x1, #0x20
 728:	add	x2, x2, #0x20
 72c:	add	x3, x3, #0x20
 730:	add	x4, x4, #0x20
 734:	add	x5, x5, #0x20
 738:	add	x6, x6, #0x20
 73c:	add	x7, x7, #0x20
 740:	add	x8, x8, #0x20
 744:	add	x19, x19, #0x120
 748:	subs	x11, x11, #0x1
 74c:	b.ne	0x544  // b.any
 750:	add	x1, x1, #0x100
 754:	add	x2, x2, #0x100
 758:	add	x3, x3, #0x100
 75c:	add	x4, x4, #0x100
 760:	add	x5, x5, #0x100
 764:	add	x6, x6, #0x100
 768:	add	x7, x7, #0x100
 76c:	add	x8, x8, #0x100
 770:	b	0xf40
 774:	ldr	x1, [x0]
 778:	ldr	x7, [x0, #8]
 77c:	ldr	x3, [x0, #16]
 780:	ldr	x9, [x0, #248]
 784:	ldr	x6, [x0, #344]
 788:	mov	x11, #0x0                   	// #0
 78c:	mov	x12, x6
 790:	mov	x16, x3
 794:	mov	x17, x1
 798:	mov	x27, x7
 79c:	cmp	x12, #0x3
 7a0:	b.lt	0x98c  // b.tstop
 7a4:	mov	x2, x1
 7a8:	mov	x5, x3
 7ac:	mov	z4.s, #0
 7b0:	mov	z5.s, #0
 7b4:	mov	z6.s, #0
 7b8:	mov	z7.s, #0
 7bc:	mov	z8.s, #0
 7c0:	mov	z9.s, #0
 7c4:	mov	z10.s, #0
 7c8:	mov	z11.s, #0
 7cc:	mov	z12.s, #0
 7d0:	mov	z13.s, #0
 7d4:	mov	z14.s, #0
 7d8:	mov	z15.s, #0
 7dc:	cmp	x9, #0x0
 7e0:	b.eq	0x920  // b.none
 7e4:	mov	x10, x9
 7e8:	add	x20, x2, #0x0
 7ec:	add	x21, x5, #0x0
 7f0:	ld1w	{z0.s}, p0/z, [x21]
 7f4:	ld1w	{z17.s}, p0/z, [x20]
 7f8:	fmla	z5.s, p0/m, z17.s, z0.s
 7fc:	ld1w	{z18.s}, p0/z, [x20, #4, mul vl]
 800:	fmla	z6.s, p0/m, z18.s, z0.s
 804:	add	x28, x20, #0x100
 808:	ld1w	{z19.s}, p0/z, [x28]
 80c:	fmla	z7.s, p0/m, z19.s, z0.s
 810:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 814:	fmla	z4.s, p0/m, z17.s, z0.s
 818:	fmla	z5.s, p0/m, z18.s, z0.s
 81c:	fmla	z6.s, p0/m, z19.s, z0.s
 820:	add	x28, x20, #0x180
 824:	ld1w	{z20.s}, p0/z, [x28]
 828:	fmla	z7.s, p0/m, z20.s, z0.s
 82c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 830:	fmla	z4.s, p0/m, z18.s, z0.s
 834:	fmla	z5.s, p0/m, z19.s, z0.s
 838:	fmla	z6.s, p0/m, z20.s, z0.s
 83c:	add	x28, x20, #0x200
 840:	ld1w	{z21.s}, p0/z, [x28]
 844:	fmla	z7.s, p0/m, z21.s, z0.s
 848:	add	x20, x2, #0x20
 84c:	add	x21, x5, #0x120
 850:	ld1w	{z0.s}, p0/z, [x21]
 854:	ld1w	{z17.s}, p0/z, [x20]
 858:	fmla	z9.s, p0/m, z17.s, z0.s
 85c:	ld1w	{z18.s}, p0/z, [x20, #4, mul vl]
 860:	fmla	z10.s, p0/m, z18.s, z0.s
 864:	add	x28, x20, #0x100
 868:	ld1w	{z19.s}, p0/z, [x28]
 86c:	fmla	z11.s, p0/m, z19.s, z0.s
 870:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 874:	fmla	z8.s, p0/m, z17.s, z0.s
 878:	fmla	z9.s, p0/m, z18.s, z0.s
 87c:	fmla	z10.s, p0/m, z19.s, z0.s
 880:	add	x28, x20, #0x180
 884:	ld1w	{z20.s}, p0/z, [x28]
 888:	fmla	z11.s, p0/m, z20.s, z0.s
 88c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 890:	fmla	z8.s, p0/m, z18.s, z0.s
 894:	fmla	z9.s, p0/m, z19.s, z0.s
 898:	fmla	z10.s, p0/m, z20.s, z0.s
 89c:	add	x28, x20, #0x200
 8a0:	ld1w	{z21.s}, p0/z, [x28]
 8a4:	fmla	z11.s, p0/m, z21.s, z0.s
 8a8:	add	x20, x2, #0x40
 8ac:	add	x21, x5, #0x240
 8b0:	ld1w	{z0.s}, p0/z, [x21]
 8b4:	ld1w	{z17.s}, p0/z, [x20]
 8b8:	fmla	z13.s, p0/m, z17.s, z0.s
 8bc:	ld1w	{z18.s}, p0/z, [x20, #4, mul vl]
 8c0:	fmla	z14.s, p0/m, z18.s, z0.s
 8c4:	add	x28, x20, #0x100
 8c8:	ld1w	{z19.s}, p0/z, [x28]
 8cc:	fmla	z15.s, p0/m, z19.s, z0.s
 8d0:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 8d4:	fmla	z12.s, p0/m, z17.s, z0.s
 8d8:	fmla	z13.s, p0/m, z18.s, z0.s
 8dc:	fmla	z14.s, p0/m, z19.s, z0.s
 8e0:	add	x28, x20, #0x180
 8e4:	ld1w	{z20.s}, p0/z, [x28]
 8e8:	fmla	z15.s, p0/m, z20.s, z0.s
 8ec:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 8f0:	fmla	z12.s, p0/m, z18.s, z0.s
 8f4:	fmla	z13.s, p0/m, z19.s, z0.s
 8f8:	fmla	z14.s, p0/m, z20.s, z0.s
 8fc:	add	x28, x20, #0x200
 900:	ld1w	{z21.s}, p0/z, [x28]
 904:	fmla	z15.s, p0/m, z21.s, z0.s
 908:	add	x5, x5, #0x60
 90c:	mov	x15, #0x4b00                	// #19200
 910:	add	x2, x2, x15
 914:	sub	x10, x10, #0x1
 918:	cmp	x10, #0x0
 91c:	b.gt	0x7e8
 920:	add	x20, x7, #0x0
 924:	st1w	{z4.s}, p0, [x20]
 928:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 92c:	add	x28, x20, #0x100
 930:	st1w	{z6.s}, p0, [x28]
 934:	add	x28, x20, #0x180
 938:	st1w	{z7.s}, p0, [x28]
 93c:	add	x20, x7, #0x20
 940:	st1w	{z8.s}, p0, [x20]
 944:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 948:	add	x28, x20, #0x100
 94c:	st1w	{z10.s}, p0, [x28]
 950:	add	x28, x20, #0x180
 954:	st1w	{z11.s}, p0, [x28]
 958:	add	x20, x7, #0x40
 95c:	st1w	{z12.s}, p0, [x20]
 960:	st1w	{z13.s}, p0, [x20, #4, mul vl]
 964:	add	x28, x20, #0x100
 968:	st1w	{z14.s}, p0, [x28]
 96c:	add	x28, x20, #0x180
 970:	st1w	{z15.s}, p0, [x28]
 974:	add	x3, x3, #0x360
 978:	add	x1, x1, #0x60
 97c:	add	x7, x7, #0x60
 980:	sub	x12, x12, #0x3
 984:	cmp	x12, #0x3
 988:	b.ge	0x7a4  // b.tcont
 98c:	cmp	x12, #0x0
 990:	b.le	0xa4c
 994:	mov	x2, x1
 998:	mov	x5, x3
 99c:	mov	z4.s, #0
 9a0:	mov	z5.s, #0
 9a4:	mov	z6.s, #0
 9a8:	mov	z7.s, #0
 9ac:	cmp	x9, #0x0
 9b0:	b.eq	0xa30  // b.none
 9b4:	mov	x10, x9
 9b8:	add	x20, x2, #0x0
 9bc:	add	x21, x5, #0x0
 9c0:	ld1w	{z0.s}, p0/z, [x21]
 9c4:	ld1w	{z9.s}, p0/z, [x20]
 9c8:	fmla	z5.s, p0/m, z9.s, z0.s
 9cc:	ld1w	{z10.s}, p0/z, [x20, #4, mul vl]
 9d0:	fmla	z6.s, p0/m, z10.s, z0.s
 9d4:	add	x28, x20, #0x100
 9d8:	ld1w	{z11.s}, p0/z, [x28]
 9dc:	fmla	z7.s, p0/m, z11.s, z0.s
 9e0:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 9e4:	fmla	z4.s, p0/m, z9.s, z0.s
 9e8:	fmla	z5.s, p0/m, z10.s, z0.s
 9ec:	fmla	z6.s, p0/m, z11.s, z0.s
 9f0:	add	x28, x20, #0x180
 9f4:	ld1w	{z12.s}, p0/z, [x28]
 9f8:	fmla	z7.s, p0/m, z12.s, z0.s
 9fc:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 a00:	fmla	z4.s, p0/m, z10.s, z0.s
 a04:	fmla	z5.s, p0/m, z11.s, z0.s
 a08:	fmla	z6.s, p0/m, z12.s, z0.s
 a0c:	add	x28, x20, #0x200
 a10:	ld1w	{z13.s}, p0/z, [x28]
 a14:	fmla	z7.s, p0/m, z13.s, z0.s
 a18:	add	x5, x5, #0x60
 a1c:	mov	x15, #0x4b00                	// #19200
 a20:	add	x2, x2, x15
 a24:	sub	x10, x10, #0x1
 a28:	cmp	x10, #0x0
 a2c:	b.gt	0x9b8
 a30:	add	x20, x7, #0x0
 a34:	st1w	{z4.s}, p0, [x20]
 a38:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 a3c:	add	x28, x20, #0x100
 a40:	st1w	{z6.s}, p0, [x28]
 a44:	add	x28, x20, #0x180
 a48:	st1w	{z7.s}, p0, [x28]
 a4c:	mov	x7, x27
 a50:	mov	x1, x17
 a54:	mov	x3, x16
 a58:	add	x1, x1, #0x180
 a5c:	add	x7, x7, #0x200
 a60:	add	x11, x11, #0x1
 a64:	mov	x12, x6
 a68:	mov	x16, x3
 a6c:	mov	x17, x1
 a70:	mov	x27, x7
 a74:	cmp	x12, #0x3
 a78:	b.lt	0xc88  // b.tstop
 a7c:	mov	x2, x1
 a80:	mov	x5, x3
 a84:	mov	z4.s, #0
 a88:	mov	z5.s, #0
 a8c:	mov	z6.s, #0
 a90:	mov	z7.s, #0
 a94:	mov	z8.s, #0
 a98:	mov	z9.s, #0
 a9c:	mov	z10.s, #0
 aa0:	mov	z11.s, #0
 aa4:	mov	z12.s, #0
 aa8:	mov	z13.s, #0
 aac:	mov	z14.s, #0
 ab0:	mov	z15.s, #0
 ab4:	cmp	x9, #0x0
 ab8:	b.eq	0xc1c  // b.none
 abc:	mov	x10, x9
 ac0:	add	x20, x2, #0x0
 ac4:	add	x21, x5, #0x0
 ac8:	ld1w	{z0.s}, p0/z, [x21]
 acc:	ld1w	{z16.s}, p0/z, [x20]
 ad0:	fmla	z4.s, p0/m, z16.s, z0.s
 ad4:	ld1w	{z17.s}, p0/z, [x20, #4, mul vl]
 ad8:	fmla	z5.s, p0/m, z17.s, z0.s
 adc:	add	x28, x20, #0x100
 ae0:	ld1w	{z18.s}, p0/z, [x28]
 ae4:	fmla	z6.s, p0/m, z18.s, z0.s
 ae8:	add	x28, x20, #0x180
 aec:	ld1w	{z19.s}, p0/z, [x28]
 af0:	fmla	z7.s, p0/m, z19.s, z0.s
 af4:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 af8:	fmla	z4.s, p0/m, z17.s, z0.s
 afc:	fmla	z5.s, p0/m, z18.s, z0.s
 b00:	fmla	z6.s, p0/m, z19.s, z0.s
 b04:	add	x28, x20, #0x200
 b08:	ld1w	{z20.s}, p0/z, [x28]
 b0c:	fmla	z7.s, p0/m, z20.s, z0.s
 b10:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 b14:	fmla	z4.s, p0/m, z18.s, z0.s
 b18:	fmla	z5.s, p0/m, z19.s, z0.s
 b1c:	fmla	z6.s, p0/m, z20.s, z0.s
 b20:	add	x28, x20, #0x280
 b24:	ld1w	{z21.s}, p0/z, [x28]
 b28:	fmla	z7.s, p0/m, z21.s, z0.s
 b2c:	add	x20, x2, #0x20
 b30:	add	x21, x5, #0x120
 b34:	ld1w	{z0.s}, p0/z, [x21]
 b38:	ld1w	{z16.s}, p0/z, [x20]
 b3c:	fmla	z8.s, p0/m, z16.s, z0.s
 b40:	ld1w	{z17.s}, p0/z, [x20, #4, mul vl]
 b44:	fmla	z9.s, p0/m, z17.s, z0.s
 b48:	add	x28, x20, #0x100
 b4c:	ld1w	{z18.s}, p0/z, [x28]
 b50:	fmla	z10.s, p0/m, z18.s, z0.s
 b54:	add	x28, x20, #0x180
 b58:	ld1w	{z19.s}, p0/z, [x28]
 b5c:	fmla	z11.s, p0/m, z19.s, z0.s
 b60:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 b64:	fmla	z8.s, p0/m, z17.s, z0.s
 b68:	fmla	z9.s, p0/m, z18.s, z0.s
 b6c:	fmla	z10.s, p0/m, z19.s, z0.s
 b70:	add	x28, x20, #0x200
 b74:	ld1w	{z20.s}, p0/z, [x28]
 b78:	fmla	z11.s, p0/m, z20.s, z0.s
 b7c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 b80:	fmla	z8.s, p0/m, z18.s, z0.s
 b84:	fmla	z9.s, p0/m, z19.s, z0.s
 b88:	fmla	z10.s, p0/m, z20.s, z0.s
 b8c:	add	x28, x20, #0x280
 b90:	ld1w	{z21.s}, p0/z, [x28]
 b94:	fmla	z11.s, p0/m, z21.s, z0.s
 b98:	add	x20, x2, #0x40
 b9c:	add	x21, x5, #0x240
 ba0:	ld1w	{z0.s}, p0/z, [x21]
 ba4:	ld1w	{z16.s}, p0/z, [x20]
 ba8:	fmla	z12.s, p0/m, z16.s, z0.s
 bac:	ld1w	{z17.s}, p0/z, [x20, #4, mul vl]
 bb0:	fmla	z13.s, p0/m, z17.s, z0.s
 bb4:	add	x28, x20, #0x100
 bb8:	ld1w	{z18.s}, p0/z, [x28]
 bbc:	fmla	z14.s, p0/m, z18.s, z0.s
 bc0:	add	x28, x20, #0x180
 bc4:	ld1w	{z19.s}, p0/z, [x28]
 bc8:	fmla	z15.s, p0/m, z19.s, z0.s
 bcc:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 bd0:	fmla	z12.s, p0/m, z17.s, z0.s
 bd4:	fmla	z13.s, p0/m, z18.s, z0.s
 bd8:	fmla	z14.s, p0/m, z19.s, z0.s
 bdc:	add	x28, x20, #0x200
 be0:	ld1w	{z20.s}, p0/z, [x28]
 be4:	fmla	z15.s, p0/m, z20.s, z0.s
 be8:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 bec:	fmla	z12.s, p0/m, z18.s, z0.s
 bf0:	fmla	z13.s, p0/m, z19.s, z0.s
 bf4:	fmla	z14.s, p0/m, z20.s, z0.s
 bf8:	add	x28, x20, #0x280
 bfc:	ld1w	{z21.s}, p0/z, [x28]
 c00:	fmla	z15.s, p0/m, z21.s, z0.s
 c04:	add	x5, x5, #0x60
 c08:	mov	x15, #0x4b00                	// #19200
 c0c:	add	x2, x2, x15
 c10:	sub	x10, x10, #0x1
 c14:	cmp	x10, #0x0
 c18:	b.gt	0xac0
 c1c:	add	x20, x7, #0x0
 c20:	st1w	{z4.s}, p0, [x20]
 c24:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 c28:	add	x28, x20, #0x100
 c2c:	st1w	{z6.s}, p0, [x28]
 c30:	add	x28, x20, #0x180
 c34:	st1w	{z7.s}, p0, [x28]
 c38:	add	x20, x7, #0x20
 c3c:	st1w	{z8.s}, p0, [x20]
 c40:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 c44:	add	x28, x20, #0x100
 c48:	st1w	{z10.s}, p0, [x28]
 c4c:	add	x28, x20, #0x180
 c50:	st1w	{z11.s}, p0, [x28]
 c54:	add	x20, x7, #0x40
 c58:	st1w	{z12.s}, p0, [x20]
 c5c:	st1w	{z13.s}, p0, [x20, #4, mul vl]
 c60:	add	x28, x20, #0x100
 c64:	st1w	{z14.s}, p0, [x28]
 c68:	add	x28, x20, #0x180
 c6c:	st1w	{z15.s}, p0, [x28]
 c70:	add	x3, x3, #0x360
 c74:	add	x1, x1, #0x60
 c78:	add	x7, x7, #0x60
 c7c:	sub	x12, x12, #0x3
 c80:	cmp	x12, #0x3
 c84:	b.ge	0xa7c  // b.tcont
 c88:	cmp	x12, #0x0
 c8c:	b.le	0xd54
 c90:	mov	x2, x1
 c94:	mov	x5, x3
 c98:	mov	z4.s, #0
 c9c:	mov	z5.s, #0
 ca0:	mov	z6.s, #0
 ca4:	mov	z7.s, #0
 ca8:	cmp	x9, #0x0
 cac:	b.eq	0xd38  // b.none
 cb0:	mov	x10, x9
 cb4:	add	x20, x2, #0x0
 cb8:	add	x21, x5, #0x0
 cbc:	ld1w	{z0.s}, p0/z, [x21]
 cc0:	ld1w	{z8.s}, p0/z, [x20]
 cc4:	fmla	z4.s, p0/m, z8.s, z0.s
 cc8:	ld1w	{z9.s}, p0/z, [x20, #4, mul vl]
 ccc:	fmla	z5.s, p0/m, z9.s, z0.s
 cd0:	add	x28, x20, #0x100
 cd4:	ld1w	{z10.s}, p0/z, [x28]
 cd8:	fmla	z6.s, p0/m, z10.s, z0.s
 cdc:	add	x28, x20, #0x180
 ce0:	ld1w	{z11.s}, p0/z, [x28]
 ce4:	fmla	z7.s, p0/m, z11.s, z0.s
 ce8:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 cec:	fmla	z4.s, p0/m, z9.s, z0.s
 cf0:	fmla	z5.s, p0/m, z10.s, z0.s
 cf4:	fmla	z6.s, p0/m, z11.s, z0.s
 cf8:	add	x28, x20, #0x200
 cfc:	ld1w	{z12.s}, p0/z, [x28]
 d00:	fmla	z7.s, p0/m, z12.s, z0.s
 d04:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 d08:	fmla	z4.s, p0/m, z10.s, z0.s
 d0c:	fmla	z5.s, p0/m, z11.s, z0.s
 d10:	fmla	z6.s, p0/m, z12.s, z0.s
 d14:	add	x28, x20, #0x280
 d18:	ld1w	{z13.s}, p0/z, [x28]
 d1c:	fmla	z7.s, p0/m, z13.s, z0.s
 d20:	add	x5, x5, #0x60
 d24:	mov	x15, #0x4b00                	// #19200
 d28:	add	x2, x2, x15
 d2c:	sub	x10, x10, #0x1
 d30:	cmp	x10, #0x0
 d34:	b.gt	0xcb4
 d38:	add	x20, x7, #0x0
 d3c:	st1w	{z4.s}, p0, [x20]
 d40:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 d44:	add	x28, x20, #0x100
 d48:	st1w	{z6.s}, p0, [x28]
 d4c:	add	x28, x20, #0x180
 d50:	st1w	{z7.s}, p0, [x28]
 d54:	mov	x7, x27
 d58:	mov	x1, x17
 d5c:	mov	x3, x16
 d60:	add	x1, x1, #0x200
 d64:	add	x7, x7, #0x200
 d68:	add	x11, x11, #0x1
 d6c:	cmp	x11, #0x25
 d70:	b.lt	0xa64  // b.tstop
 d74:	mov	x12, x6
 d78:	mov	x16, x3
 d7c:	mov	x17, x1
 d80:	mov	x27, x7
 d84:	cmp	x12, #0x3
 d88:	b.lt	0xeb4  // b.tstop
 d8c:	mov	x2, x1
 d90:	mov	x5, x3
 d94:	mov	z4.s, #0
 d98:	mov	z5.s, #0
 d9c:	mov	z6.s, #0
 da0:	mov	z7.s, #0
 da4:	mov	z8.s, #0
 da8:	mov	z9.s, #0
 dac:	cmp	x9, #0x0
 db0:	b.eq	0xe78  // b.none
 db4:	mov	x10, x9
 db8:	add	x20, x2, #0x0
 dbc:	add	x21, x5, #0x0
 dc0:	ld1w	{z0.s}, p0/z, [x21]
 dc4:	ld1w	{z10.s}, p0/z, [x20]
 dc8:	fmla	z4.s, p0/m, z10.s, z0.s
 dcc:	ld1w	{z11.s}, p0/z, [x20, #4, mul vl]
 dd0:	fmla	z5.s, p0/m, z11.s, z0.s
 dd4:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 dd8:	fmla	z4.s, p0/m, z11.s, z0.s
 ddc:	add	x28, x20, #0x100
 de0:	ld1w	{z12.s}, p0/z, [x28]
 de4:	fmla	z5.s, p0/m, z12.s, z0.s
 de8:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 dec:	fmla	z4.s, p0/m, z12.s, z0.s
 df0:	add	x20, x2, #0x20
 df4:	add	x21, x5, #0x120
 df8:	ld1w	{z0.s}, p0/z, [x21]
 dfc:	ld1w	{z10.s}, p0/z, [x20]
 e00:	fmla	z6.s, p0/m, z10.s, z0.s
 e04:	ld1w	{z11.s}, p0/z, [x20, #4, mul vl]
 e08:	fmla	z7.s, p0/m, z11.s, z0.s
 e0c:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 e10:	fmla	z6.s, p0/m, z11.s, z0.s
 e14:	add	x28, x20, #0x100
 e18:	ld1w	{z12.s}, p0/z, [x28]
 e1c:	fmla	z7.s, p0/m, z12.s, z0.s
 e20:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 e24:	fmla	z6.s, p0/m, z12.s, z0.s
 e28:	add	x20, x2, #0x40
 e2c:	add	x21, x5, #0x240
 e30:	ld1w	{z0.s}, p0/z, [x21]
 e34:	ld1w	{z10.s}, p0/z, [x20]
 e38:	fmla	z8.s, p0/m, z10.s, z0.s
 e3c:	ld1w	{z11.s}, p0/z, [x20, #4, mul vl]
 e40:	fmla	z9.s, p0/m, z11.s, z0.s
 e44:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 e48:	fmla	z8.s, p0/m, z11.s, z0.s
 e4c:	add	x28, x20, #0x100
 e50:	ld1w	{z12.s}, p0/z, [x28]
 e54:	fmla	z9.s, p0/m, z12.s, z0.s
 e58:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 e5c:	fmla	z8.s, p0/m, z12.s, z0.s
 e60:	add	x5, x5, #0x60
 e64:	mov	x15, #0x4b00                	// #19200
 e68:	add	x2, x2, x15
 e6c:	sub	x10, x10, #0x1
 e70:	cmp	x10, #0x0
 e74:	b.gt	0xdb8
 e78:	add	x20, x7, #0x0
 e7c:	st1w	{z4.s}, p0, [x20]
 e80:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 e84:	add	x20, x7, #0x20
 e88:	st1w	{z6.s}, p0, [x20]
 e8c:	st1w	{z7.s}, p0, [x20, #4, mul vl]
 e90:	add	x20, x7, #0x40
 e94:	st1w	{z8.s}, p0, [x20]
 e98:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 e9c:	add	x3, x3, #0x360
 ea0:	add	x1, x1, #0x60
 ea4:	add	x7, x7, #0x60
 ea8:	sub	x12, x12, #0x3
 eac:	cmp	x12, #0x3
 eb0:	b.ge	0xd8c  // b.tcont
 eb4:	cmp	x12, #0x0
 eb8:	b.le	0xf34
 ebc:	mov	x2, x1
 ec0:	mov	x5, x3
 ec4:	mov	z4.s, #0
 ec8:	mov	z5.s, #0
 ecc:	cmp	x9, #0x0
 ed0:	b.eq	0xf28  // b.none
 ed4:	mov	x10, x9
 ed8:	add	x20, x2, #0x0
 edc:	add	x21, x5, #0x0
 ee0:	ld1w	{z0.s}, p0/z, [x21]
 ee4:	ld1w	{z6.s}, p0/z, [x20]
 ee8:	fmla	z4.s, p0/m, z6.s, z0.s
 eec:	ld1w	{z7.s}, p0/z, [x20, #4, mul vl]
 ef0:	fmla	z5.s, p0/m, z7.s, z0.s
 ef4:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 ef8:	fmla	z4.s, p0/m, z7.s, z0.s
 efc:	add	x28, x20, #0x100
 f00:	ld1w	{z8.s}, p0/z, [x28]
 f04:	fmla	z5.s, p0/m, z8.s, z0.s
 f08:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 f0c:	fmla	z4.s, p0/m, z8.s, z0.s
 f10:	add	x5, x5, #0x60
 f14:	mov	x15, #0x4b00                	// #19200
 f18:	add	x2, x2, x15
 f1c:	sub	x10, x10, #0x1
 f20:	cmp	x10, #0x0
 f24:	b.gt	0xed8
 f28:	add	x20, x7, #0x0
 f2c:	st1w	{z4.s}, p0, [x20]
 f30:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 f34:	mov	x7, x27
 f38:	mov	x1, x17
 f3c:	mov	x3, x16
 f40:	mov	x9, sp
 f44:	ld4	{v8.d-v11.d}[0], [x9], #32
 f48:	ld4	{v12.d-v15.d}[0], [x9], #32
 f4c:	ldp	x19, x20, [x9], #16
 f50:	ldp	x21, x22, [x9], #16
 f54:	ldp	x23, x24, [x9], #16
 f58:	ldp	x25, x26, [x9], #16
 f5c:	ldp	x27, x28, [x9], #16
 f60:	add	sp, sp, #0x90
 f64:	ldp	x29, x30, [sp], #16
 f68:	ret
