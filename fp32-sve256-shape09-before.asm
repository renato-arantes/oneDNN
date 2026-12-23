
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
  3c:	ldr	x1, [x0]
  40:	ldr	x7, [x0, #8]
  44:	ldr	x3, [x0, #16]
  48:	ldr	x9, [x0, #248]
  4c:	ldr	x6, [x0, #344]
  50:	mov	x11, #0x0                   	// #0
  54:	mov	x12, x6
  58:	mov	x16, x3
  5c:	mov	x17, x1
  60:	mov	x27, x7
  64:	cmp	x12, #0x3
  68:	b.lt	0x2c0  // b.tstop
  6c:	mov	x2, x1
  70:	mov	x5, x3
  74:	mov	z4.s, #0
  78:	mov	z5.s, #0
  7c:	mov	z6.s, #0
  80:	mov	z7.s, #0
  84:	mov	z8.s, #0
  88:	mov	z9.s, #0
  8c:	mov	z10.s, #0
  90:	mov	z11.s, #0
  94:	mov	z12.s, #0
  98:	mov	z13.s, #0
  9c:	mov	z14.s, #0
  a0:	mov	z15.s, #0
  a4:	cmp	x9, #0x0
  a8:	b.eq	0x254  // b.none
  ac:	mov	x10, x9
  b0:	add	x20, x2, #0x0
  b4:	add	x21, x5, #0x0
  b8:	ld1w	{z0.s}, p0/z, [x21]
  bc:	ld1w	{z2.s}, p0/z, [x20]
  c0:	fmla	z5.s, p0/m, z2.s, z0.s
  c4:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
  c8:	fmla	z6.s, p0/m, z2.s, z0.s
  cc:	add	x28, x20, #0x100
  d0:	ld1w	{z2.s}, p0/z, [x28]
  d4:	fmla	z7.s, p0/m, z2.s, z0.s
  d8:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
  dc:	ld1w	{z2.s}, p0/z, [x20]
  e0:	fmla	z4.s, p0/m, z2.s, z0.s
  e4:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
  e8:	fmla	z5.s, p0/m, z2.s, z0.s
  ec:	add	x28, x20, #0x100
  f0:	ld1w	{z2.s}, p0/z, [x28]
  f4:	fmla	z6.s, p0/m, z2.s, z0.s
  f8:	add	x28, x20, #0x180
  fc:	ld1w	{z2.s}, p0/z, [x28]
 100:	fmla	z7.s, p0/m, z2.s, z0.s
 104:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 108:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 10c:	fmla	z4.s, p0/m, z2.s, z0.s
 110:	add	x28, x20, #0x100
 114:	ld1w	{z2.s}, p0/z, [x28]
 118:	fmla	z5.s, p0/m, z2.s, z0.s
 11c:	add	x28, x20, #0x180
 120:	ld1w	{z2.s}, p0/z, [x28]
 124:	fmla	z6.s, p0/m, z2.s, z0.s
 128:	add	x28, x20, #0x200
 12c:	ld1w	{z2.s}, p0/z, [x28]
 130:	fmla	z7.s, p0/m, z2.s, z0.s
 134:	add	x20, x2, #0x20
 138:	add	x21, x5, #0x120
 13c:	ld1w	{z0.s}, p0/z, [x21]
 140:	ld1w	{z2.s}, p0/z, [x20]
 144:	fmla	z9.s, p0/m, z2.s, z0.s
 148:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 14c:	fmla	z10.s, p0/m, z2.s, z0.s
 150:	add	x28, x20, #0x100
 154:	ld1w	{z2.s}, p0/z, [x28]
 158:	fmla	z11.s, p0/m, z2.s, z0.s
 15c:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 160:	ld1w	{z2.s}, p0/z, [x20]
 164:	fmla	z8.s, p0/m, z2.s, z0.s
 168:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 16c:	fmla	z9.s, p0/m, z2.s, z0.s
 170:	add	x28, x20, #0x100
 174:	ld1w	{z2.s}, p0/z, [x28]
 178:	fmla	z10.s, p0/m, z2.s, z0.s
 17c:	add	x28, x20, #0x180
 180:	ld1w	{z2.s}, p0/z, [x28]
 184:	fmla	z11.s, p0/m, z2.s, z0.s
 188:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 18c:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 190:	fmla	z8.s, p0/m, z2.s, z0.s
 194:	add	x28, x20, #0x100
 198:	ld1w	{z2.s}, p0/z, [x28]
 19c:	fmla	z9.s, p0/m, z2.s, z0.s
 1a0:	add	x28, x20, #0x180
 1a4:	ld1w	{z2.s}, p0/z, [x28]
 1a8:	fmla	z10.s, p0/m, z2.s, z0.s
 1ac:	add	x28, x20, #0x200
 1b0:	ld1w	{z2.s}, p0/z, [x28]
 1b4:	fmla	z11.s, p0/m, z2.s, z0.s
 1b8:	add	x20, x2, #0x40
 1bc:	add	x21, x5, #0x240
 1c0:	ld1w	{z0.s}, p0/z, [x21]
 1c4:	ld1w	{z2.s}, p0/z, [x20]
 1c8:	fmla	z13.s, p0/m, z2.s, z0.s
 1cc:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 1d0:	fmla	z14.s, p0/m, z2.s, z0.s
 1d4:	add	x28, x20, #0x100
 1d8:	ld1w	{z2.s}, p0/z, [x28]
 1dc:	fmla	z15.s, p0/m, z2.s, z0.s
 1e0:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 1e4:	ld1w	{z2.s}, p0/z, [x20]
 1e8:	fmla	z12.s, p0/m, z2.s, z0.s
 1ec:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 1f0:	fmla	z13.s, p0/m, z2.s, z0.s
 1f4:	add	x28, x20, #0x100
 1f8:	ld1w	{z2.s}, p0/z, [x28]
 1fc:	fmla	z14.s, p0/m, z2.s, z0.s
 200:	add	x28, x20, #0x180
 204:	ld1w	{z2.s}, p0/z, [x28]
 208:	fmla	z15.s, p0/m, z2.s, z0.s
 20c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 210:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 214:	fmla	z12.s, p0/m, z2.s, z0.s
 218:	add	x28, x20, #0x100
 21c:	ld1w	{z2.s}, p0/z, [x28]
 220:	fmla	z13.s, p0/m, z2.s, z0.s
 224:	add	x28, x20, #0x180
 228:	ld1w	{z2.s}, p0/z, [x28]
 22c:	fmla	z14.s, p0/m, z2.s, z0.s
 230:	add	x28, x20, #0x200
 234:	ld1w	{z2.s}, p0/z, [x28]
 238:	fmla	z15.s, p0/m, z2.s, z0.s
 23c:	add	x5, x5, #0x60
 240:	mov	x15, #0x4b00                	// #19200
 244:	add	x2, x2, x15
 248:	sub	x10, x10, #0x1
 24c:	cmp	x10, #0x0
 250:	b.gt	0xb0
 254:	add	x20, x7, #0x0
 258:	st1w	{z4.s}, p0, [x20]
 25c:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 260:	add	x28, x20, #0x100
 264:	st1w	{z6.s}, p0, [x28]
 268:	add	x28, x20, #0x180
 26c:	st1w	{z7.s}, p0, [x28]
 270:	add	x20, x7, #0x20
 274:	st1w	{z8.s}, p0, [x20]
 278:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 27c:	add	x28, x20, #0x100
 280:	st1w	{z10.s}, p0, [x28]
 284:	add	x28, x20, #0x180
 288:	st1w	{z11.s}, p0, [x28]
 28c:	add	x20, x7, #0x40
 290:	st1w	{z12.s}, p0, [x20]
 294:	st1w	{z13.s}, p0, [x20, #4, mul vl]
 298:	add	x28, x20, #0x100
 29c:	st1w	{z14.s}, p0, [x28]
 2a0:	add	x28, x20, #0x180
 2a4:	st1w	{z15.s}, p0, [x28]
 2a8:	add	x3, x3, #0x360
 2ac:	add	x1, x1, #0x60
 2b0:	add	x7, x7, #0x60
 2b4:	sub	x12, x12, #0x3
 2b8:	cmp	x12, #0x3
 2bc:	b.ge	0x6c  // b.tcont
 2c0:	cmp	x12, #0x0
 2c4:	b.le	0x3a4
 2c8:	mov	x2, x1
 2cc:	mov	x5, x3
 2d0:	mov	z4.s, #0
 2d4:	mov	z5.s, #0
 2d8:	mov	z6.s, #0
 2dc:	mov	z7.s, #0
 2e0:	cmp	x9, #0x0
 2e4:	b.eq	0x388  // b.none
 2e8:	mov	x10, x9
 2ec:	add	x20, x2, #0x0
 2f0:	add	x21, x5, #0x0
 2f4:	ld1w	{z0.s}, p0/z, [x21]
 2f8:	ld1w	{z2.s}, p0/z, [x20]
 2fc:	fmla	z5.s, p0/m, z2.s, z0.s
 300:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 304:	fmla	z6.s, p0/m, z2.s, z0.s
 308:	add	x28, x20, #0x100
 30c:	ld1w	{z2.s}, p0/z, [x28]
 310:	fmla	z7.s, p0/m, z2.s, z0.s
 314:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 318:	ld1w	{z2.s}, p0/z, [x20]
 31c:	fmla	z4.s, p0/m, z2.s, z0.s
 320:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 324:	fmla	z5.s, p0/m, z2.s, z0.s
 328:	add	x28, x20, #0x100
 32c:	ld1w	{z2.s}, p0/z, [x28]
 330:	fmla	z6.s, p0/m, z2.s, z0.s
 334:	add	x28, x20, #0x180
 338:	ld1w	{z2.s}, p0/z, [x28]
 33c:	fmla	z7.s, p0/m, z2.s, z0.s
 340:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 344:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 348:	fmla	z4.s, p0/m, z2.s, z0.s
 34c:	add	x28, x20, #0x100
 350:	ld1w	{z2.s}, p0/z, [x28]
 354:	fmla	z5.s, p0/m, z2.s, z0.s
 358:	add	x28, x20, #0x180
 35c:	ld1w	{z2.s}, p0/z, [x28]
 360:	fmla	z6.s, p0/m, z2.s, z0.s
 364:	add	x28, x20, #0x200
 368:	ld1w	{z2.s}, p0/z, [x28]
 36c:	fmla	z7.s, p0/m, z2.s, z0.s
 370:	add	x5, x5, #0x60
 374:	mov	x15, #0x4b00                	// #19200
 378:	add	x2, x2, x15
 37c:	sub	x10, x10, #0x1
 380:	cmp	x10, #0x0
 384:	b.gt	0x2ec
 388:	add	x20, x7, #0x0
 38c:	st1w	{z4.s}, p0, [x20]
 390:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 394:	add	x28, x20, #0x100
 398:	st1w	{z6.s}, p0, [x28]
 39c:	add	x28, x20, #0x180
 3a0:	st1w	{z7.s}, p0, [x28]
 3a4:	mov	x7, x27
 3a8:	mov	x1, x17
 3ac:	mov	x3, x16
 3b0:	add	x1, x1, #0x180
 3b4:	add	x7, x7, #0x200
 3b8:	add	x11, x11, #0x1
 3bc:	mov	x12, x6
 3c0:	mov	x16, x3
 3c4:	mov	x17, x1
 3c8:	mov	x27, x7
 3cc:	cmp	x12, #0x3
 3d0:	b.lt	0x664  // b.tstop
 3d4:	mov	x2, x1
 3d8:	mov	x5, x3
 3dc:	mov	z4.s, #0
 3e0:	mov	z5.s, #0
 3e4:	mov	z6.s, #0
 3e8:	mov	z7.s, #0
 3ec:	mov	z8.s, #0
 3f0:	mov	z9.s, #0
 3f4:	mov	z10.s, #0
 3f8:	mov	z11.s, #0
 3fc:	mov	z12.s, #0
 400:	mov	z13.s, #0
 404:	mov	z14.s, #0
 408:	mov	z15.s, #0
 40c:	cmp	x9, #0x0
 410:	b.eq	0x5f8  // b.none
 414:	mov	x10, x9
 418:	add	x20, x2, #0x0
 41c:	add	x21, x5, #0x0
 420:	ld1w	{z0.s}, p0/z, [x21]
 424:	ld1w	{z2.s}, p0/z, [x20]
 428:	fmla	z4.s, p0/m, z2.s, z0.s
 42c:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 430:	fmla	z5.s, p0/m, z2.s, z0.s
 434:	add	x28, x20, #0x100
 438:	ld1w	{z2.s}, p0/z, [x28]
 43c:	fmla	z6.s, p0/m, z2.s, z0.s
 440:	add	x28, x20, #0x180
 444:	ld1w	{z2.s}, p0/z, [x28]
 448:	fmla	z7.s, p0/m, z2.s, z0.s
 44c:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 450:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 454:	fmla	z4.s, p0/m, z2.s, z0.s
 458:	add	x28, x20, #0x100
 45c:	ld1w	{z2.s}, p0/z, [x28]
 460:	fmla	z5.s, p0/m, z2.s, z0.s
 464:	add	x28, x20, #0x180
 468:	ld1w	{z2.s}, p0/z, [x28]
 46c:	fmla	z6.s, p0/m, z2.s, z0.s
 470:	add	x28, x20, #0x200
 474:	ld1w	{z2.s}, p0/z, [x28]
 478:	fmla	z7.s, p0/m, z2.s, z0.s
 47c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 480:	add	x28, x20, #0x100
 484:	ld1w	{z2.s}, p0/z, [x28]
 488:	fmla	z4.s, p0/m, z2.s, z0.s
 48c:	add	x28, x20, #0x180
 490:	ld1w	{z2.s}, p0/z, [x28]
 494:	fmla	z5.s, p0/m, z2.s, z0.s
 498:	add	x28, x20, #0x200
 49c:	ld1w	{z2.s}, p0/z, [x28]
 4a0:	fmla	z6.s, p0/m, z2.s, z0.s
 4a4:	add	x28, x20, #0x280
 4a8:	ld1w	{z2.s}, p0/z, [x28]
 4ac:	fmla	z7.s, p0/m, z2.s, z0.s
 4b0:	add	x20, x2, #0x20
 4b4:	add	x21, x5, #0x120
 4b8:	ld1w	{z0.s}, p0/z, [x21]
 4bc:	ld1w	{z2.s}, p0/z, [x20]
 4c0:	fmla	z8.s, p0/m, z2.s, z0.s
 4c4:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 4c8:	fmla	z9.s, p0/m, z2.s, z0.s
 4cc:	add	x28, x20, #0x100
 4d0:	ld1w	{z2.s}, p0/z, [x28]
 4d4:	fmla	z10.s, p0/m, z2.s, z0.s
 4d8:	add	x28, x20, #0x180
 4dc:	ld1w	{z2.s}, p0/z, [x28]
 4e0:	fmla	z11.s, p0/m, z2.s, z0.s
 4e4:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 4e8:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 4ec:	fmla	z8.s, p0/m, z2.s, z0.s
 4f0:	add	x28, x20, #0x100
 4f4:	ld1w	{z2.s}, p0/z, [x28]
 4f8:	fmla	z9.s, p0/m, z2.s, z0.s
 4fc:	add	x28, x20, #0x180
 500:	ld1w	{z2.s}, p0/z, [x28]
 504:	fmla	z10.s, p0/m, z2.s, z0.s
 508:	add	x28, x20, #0x200
 50c:	ld1w	{z2.s}, p0/z, [x28]
 510:	fmla	z11.s, p0/m, z2.s, z0.s
 514:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 518:	add	x28, x20, #0x100
 51c:	ld1w	{z2.s}, p0/z, [x28]
 520:	fmla	z8.s, p0/m, z2.s, z0.s
 524:	add	x28, x20, #0x180
 528:	ld1w	{z2.s}, p0/z, [x28]
 52c:	fmla	z9.s, p0/m, z2.s, z0.s
 530:	add	x28, x20, #0x200
 534:	ld1w	{z2.s}, p0/z, [x28]
 538:	fmla	z10.s, p0/m, z2.s, z0.s
 53c:	add	x28, x20, #0x280
 540:	ld1w	{z2.s}, p0/z, [x28]
 544:	fmla	z11.s, p0/m, z2.s, z0.s
 548:	add	x20, x2, #0x40
 54c:	add	x21, x5, #0x240
 550:	ld1w	{z0.s}, p0/z, [x21]
 554:	ld1w	{z2.s}, p0/z, [x20]
 558:	fmla	z12.s, p0/m, z2.s, z0.s
 55c:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 560:	fmla	z13.s, p0/m, z2.s, z0.s
 564:	add	x28, x20, #0x100
 568:	ld1w	{z2.s}, p0/z, [x28]
 56c:	fmla	z14.s, p0/m, z2.s, z0.s
 570:	add	x28, x20, #0x180
 574:	ld1w	{z2.s}, p0/z, [x28]
 578:	fmla	z15.s, p0/m, z2.s, z0.s
 57c:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 580:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 584:	fmla	z12.s, p0/m, z2.s, z0.s
 588:	add	x28, x20, #0x100
 58c:	ld1w	{z2.s}, p0/z, [x28]
 590:	fmla	z13.s, p0/m, z2.s, z0.s
 594:	add	x28, x20, #0x180
 598:	ld1w	{z2.s}, p0/z, [x28]
 59c:	fmla	z14.s, p0/m, z2.s, z0.s
 5a0:	add	x28, x20, #0x200
 5a4:	ld1w	{z2.s}, p0/z, [x28]
 5a8:	fmla	z15.s, p0/m, z2.s, z0.s
 5ac:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 5b0:	add	x28, x20, #0x100
 5b4:	ld1w	{z2.s}, p0/z, [x28]
 5b8:	fmla	z12.s, p0/m, z2.s, z0.s
 5bc:	add	x28, x20, #0x180
 5c0:	ld1w	{z2.s}, p0/z, [x28]
 5c4:	fmla	z13.s, p0/m, z2.s, z0.s
 5c8:	add	x28, x20, #0x200
 5cc:	ld1w	{z2.s}, p0/z, [x28]
 5d0:	fmla	z14.s, p0/m, z2.s, z0.s
 5d4:	add	x28, x20, #0x280
 5d8:	ld1w	{z2.s}, p0/z, [x28]
 5dc:	fmla	z15.s, p0/m, z2.s, z0.s
 5e0:	add	x5, x5, #0x60
 5e4:	mov	x15, #0x4b00                	// #19200
 5e8:	add	x2, x2, x15
 5ec:	sub	x10, x10, #0x1
 5f0:	cmp	x10, #0x0
 5f4:	b.gt	0x418
 5f8:	add	x20, x7, #0x0
 5fc:	st1w	{z4.s}, p0, [x20]
 600:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 604:	add	x28, x20, #0x100
 608:	st1w	{z6.s}, p0, [x28]
 60c:	add	x28, x20, #0x180
 610:	st1w	{z7.s}, p0, [x28]
 614:	add	x20, x7, #0x20
 618:	st1w	{z8.s}, p0, [x20]
 61c:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 620:	add	x28, x20, #0x100
 624:	st1w	{z10.s}, p0, [x28]
 628:	add	x28, x20, #0x180
 62c:	st1w	{z11.s}, p0, [x28]
 630:	add	x20, x7, #0x40
 634:	st1w	{z12.s}, p0, [x20]
 638:	st1w	{z13.s}, p0, [x20, #4, mul vl]
 63c:	add	x28, x20, #0x100
 640:	st1w	{z14.s}, p0, [x28]
 644:	add	x28, x20, #0x180
 648:	st1w	{z15.s}, p0, [x28]
 64c:	add	x3, x3, #0x360
 650:	add	x1, x1, #0x60
 654:	add	x7, x7, #0x60
 658:	sub	x12, x12, #0x3
 65c:	cmp	x12, #0x3
 660:	b.ge	0x3d4  // b.tcont
 664:	cmp	x12, #0x0
 668:	b.le	0x75c
 66c:	mov	x2, x1
 670:	mov	x5, x3
 674:	mov	z4.s, #0
 678:	mov	z5.s, #0
 67c:	mov	z6.s, #0
 680:	mov	z7.s, #0
 684:	cmp	x9, #0x0
 688:	b.eq	0x740  // b.none
 68c:	mov	x10, x9
 690:	add	x20, x2, #0x0
 694:	add	x21, x5, #0x0
 698:	ld1w	{z0.s}, p0/z, [x21]
 69c:	ld1w	{z2.s}, p0/z, [x20]
 6a0:	fmla	z4.s, p0/m, z2.s, z0.s
 6a4:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 6a8:	fmla	z5.s, p0/m, z2.s, z0.s
 6ac:	add	x28, x20, #0x100
 6b0:	ld1w	{z2.s}, p0/z, [x28]
 6b4:	fmla	z6.s, p0/m, z2.s, z0.s
 6b8:	add	x28, x20, #0x180
 6bc:	ld1w	{z2.s}, p0/z, [x28]
 6c0:	fmla	z7.s, p0/m, z2.s, z0.s
 6c4:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 6c8:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 6cc:	fmla	z4.s, p0/m, z2.s, z0.s
 6d0:	add	x28, x20, #0x100
 6d4:	ld1w	{z2.s}, p0/z, [x28]
 6d8:	fmla	z5.s, p0/m, z2.s, z0.s
 6dc:	add	x28, x20, #0x180
 6e0:	ld1w	{z2.s}, p0/z, [x28]
 6e4:	fmla	z6.s, p0/m, z2.s, z0.s
 6e8:	add	x28, x20, #0x200
 6ec:	ld1w	{z2.s}, p0/z, [x28]
 6f0:	fmla	z7.s, p0/m, z2.s, z0.s
 6f4:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 6f8:	add	x28, x20, #0x100
 6fc:	ld1w	{z2.s}, p0/z, [x28]
 700:	fmla	z4.s, p0/m, z2.s, z0.s
 704:	add	x28, x20, #0x180
 708:	ld1w	{z2.s}, p0/z, [x28]
 70c:	fmla	z5.s, p0/m, z2.s, z0.s
 710:	add	x28, x20, #0x200
 714:	ld1w	{z2.s}, p0/z, [x28]
 718:	fmla	z6.s, p0/m, z2.s, z0.s
 71c:	add	x28, x20, #0x280
 720:	ld1w	{z2.s}, p0/z, [x28]
 724:	fmla	z7.s, p0/m, z2.s, z0.s
 728:	add	x5, x5, #0x60
 72c:	mov	x15, #0x4b00                	// #19200
 730:	add	x2, x2, x15
 734:	sub	x10, x10, #0x1
 738:	cmp	x10, #0x0
 73c:	b.gt	0x690
 740:	add	x20, x7, #0x0
 744:	st1w	{z4.s}, p0, [x20]
 748:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 74c:	add	x28, x20, #0x100
 750:	st1w	{z6.s}, p0, [x28]
 754:	add	x28, x20, #0x180
 758:	st1w	{z7.s}, p0, [x28]
 75c:	mov	x7, x27
 760:	mov	x1, x17
 764:	mov	x3, x16
 768:	add	x1, x1, #0x200
 76c:	add	x7, x7, #0x200
 770:	add	x11, x11, #0x1
 774:	cmp	x11, #0x25
 778:	b.lt	0x3bc  // b.tstop
 77c:	mov	x12, x6
 780:	mov	x16, x3
 784:	mov	x17, x1
 788:	mov	x27, x7
 78c:	cmp	x12, #0x3
 790:	b.lt	0x8e0  // b.tstop
 794:	mov	x2, x1
 798:	mov	x5, x3
 79c:	mov	z4.s, #0
 7a0:	mov	z5.s, #0
 7a4:	mov	z6.s, #0
 7a8:	mov	z7.s, #0
 7ac:	mov	z8.s, #0
 7b0:	mov	z9.s, #0
 7b4:	cmp	x9, #0x0
 7b8:	b.eq	0x8a4  // b.none
 7bc:	mov	x10, x9
 7c0:	add	x20, x2, #0x0
 7c4:	add	x21, x5, #0x0
 7c8:	ld1w	{z0.s}, p0/z, [x21]
 7cc:	ld1w	{z2.s}, p0/z, [x20]
 7d0:	fmla	z4.s, p0/m, z2.s, z0.s
 7d4:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 7d8:	fmla	z5.s, p0/m, z2.s, z0.s
 7dc:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 7e0:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 7e4:	fmla	z4.s, p0/m, z2.s, z0.s
 7e8:	add	x28, x20, #0x100
 7ec:	ld1w	{z2.s}, p0/z, [x28]
 7f0:	fmla	z5.s, p0/m, z2.s, z0.s
 7f4:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 7f8:	add	x28, x20, #0x100
 7fc:	ld1w	{z2.s}, p0/z, [x28]
 800:	fmla	z4.s, p0/m, z2.s, z0.s
 804:	add	x20, x2, #0x20
 808:	add	x21, x5, #0x120
 80c:	ld1w	{z0.s}, p0/z, [x21]
 810:	ld1w	{z2.s}, p0/z, [x20]
 814:	fmla	z6.s, p0/m, z2.s, z0.s
 818:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 81c:	fmla	z7.s, p0/m, z2.s, z0.s
 820:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 824:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 828:	fmla	z6.s, p0/m, z2.s, z0.s
 82c:	add	x28, x20, #0x100
 830:	ld1w	{z2.s}, p0/z, [x28]
 834:	fmla	z7.s, p0/m, z2.s, z0.s
 838:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 83c:	add	x28, x20, #0x100
 840:	ld1w	{z2.s}, p0/z, [x28]
 844:	fmla	z6.s, p0/m, z2.s, z0.s
 848:	add	x20, x2, #0x40
 84c:	add	x21, x5, #0x240
 850:	ld1w	{z0.s}, p0/z, [x21]
 854:	ld1w	{z2.s}, p0/z, [x20]
 858:	fmla	z8.s, p0/m, z2.s, z0.s
 85c:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 860:	fmla	z9.s, p0/m, z2.s, z0.s
 864:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 868:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 86c:	fmla	z8.s, p0/m, z2.s, z0.s
 870:	add	x28, x20, #0x100
 874:	ld1w	{z2.s}, p0/z, [x28]
 878:	fmla	z9.s, p0/m, z2.s, z0.s
 87c:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 880:	add	x28, x20, #0x100
 884:	ld1w	{z2.s}, p0/z, [x28]
 888:	fmla	z8.s, p0/m, z2.s, z0.s
 88c:	add	x5, x5, #0x60
 890:	mov	x15, #0x4b00                	// #19200
 894:	add	x2, x2, x15
 898:	sub	x10, x10, #0x1
 89c:	cmp	x10, #0x0
 8a0:	b.gt	0x7c0
 8a4:	add	x20, x7, #0x0
 8a8:	st1w	{z4.s}, p0, [x20]
 8ac:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 8b0:	add	x20, x7, #0x20
 8b4:	st1w	{z6.s}, p0, [x20]
 8b8:	st1w	{z7.s}, p0, [x20, #4, mul vl]
 8bc:	add	x20, x7, #0x40
 8c0:	st1w	{z8.s}, p0, [x20]
 8c4:	st1w	{z9.s}, p0, [x20, #4, mul vl]
 8c8:	add	x3, x3, #0x360
 8cc:	add	x1, x1, #0x60
 8d0:	add	x7, x7, #0x60
 8d4:	sub	x12, x12, #0x3
 8d8:	cmp	x12, #0x3
 8dc:	b.ge	0x794  // b.tcont
 8e0:	cmp	x12, #0x0
 8e4:	b.le	0x96c
 8e8:	mov	x2, x1
 8ec:	mov	x5, x3
 8f0:	mov	z4.s, #0
 8f4:	mov	z5.s, #0
 8f8:	cmp	x9, #0x0
 8fc:	b.eq	0x960  // b.none
 900:	mov	x10, x9
 904:	add	x20, x2, #0x0
 908:	add	x21, x5, #0x0
 90c:	ld1w	{z0.s}, p0/z, [x21]
 910:	ld1w	{z2.s}, p0/z, [x20]
 914:	fmla	z4.s, p0/m, z2.s, z0.s
 918:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 91c:	fmla	z5.s, p0/m, z2.s, z0.s
 920:	ld1w	{z0.s}, p0/z, [x21, #1, mul vl]
 924:	ld1w	{z2.s}, p0/z, [x20, #4, mul vl]
 928:	fmla	z4.s, p0/m, z2.s, z0.s
 92c:	add	x28, x20, #0x100
 930:	ld1w	{z2.s}, p0/z, [x28]
 934:	fmla	z5.s, p0/m, z2.s, z0.s
 938:	ld1w	{z0.s}, p0/z, [x21, #2, mul vl]
 93c:	add	x28, x20, #0x100
 940:	ld1w	{z2.s}, p0/z, [x28]
 944:	fmla	z4.s, p0/m, z2.s, z0.s
 948:	add	x5, x5, #0x60
 94c:	mov	x15, #0x4b00                	// #19200
 950:	add	x2, x2, x15
 954:	sub	x10, x10, #0x1
 958:	cmp	x10, #0x0
 95c:	b.gt	0x904
 960:	add	x20, x7, #0x0
 964:	st1w	{z4.s}, p0, [x20]
 968:	st1w	{z5.s}, p0, [x20, #4, mul vl]
 96c:	mov	x7, x27
 970:	mov	x1, x17
 974:	mov	x3, x16
 978:	mov	x9, sp
 97c:	ld4	{v8.d-v11.d}[0], [x9], #32
 980:	ld4	{v12.d-v15.d}[0], [x9], #32
 984:	ldp	x19, x20, [x9], #16
 988:	ldp	x21, x22, [x9], #16
 98c:	ldp	x23, x24, [x9], #16
 990:	ldp	x25, x26, [x9], #16
 994:	ldp	x27, x28, [x9], #16
 998:	add	sp, sp, #0x90
 99c:	ldp	x29, x30, [sp], #16
 9a0:	ret
