// Experimental alternatives; reference remains the default until GPU A/B tests.
#define SH_WORD u64
#define SH_ROTR(x,n) hc_rotr64_S((x),(n))
#define SH_NAME sh_sha512_digest_scalar
#include "sha512_digest.inc"
#undef SH_WORD
#undef SH_ROTR
#undef SH_NAME

#if defined(SEEDHUNT_PBKDF2_PAIR2)
#define SH_WORD ulong2
#define SH_ROTR(x,n) rotate((x),(ulong2)(64-(n)))
#define SH_NAME sh_sha512_digest_pair
#include "sha512_digest.inc"
#undef SH_WORD
#undef SH_ROTR
#undef SH_NAME
#endif

DECLSPEC void sh_pbkdf2_init(PRIVATE_AS const u8 *mnemonic,
  const u32 length, PRIVATE_AS u64 *ipad, PRIVATE_AS u64 *opad,
  PRIVATE_AS u64 *first)
{
  u32 key[32];
  bip39_bytes_to_words_be(mnemonic, length, key, 32);
  sha512_hmac_ctx_t base;
  sha512_hmac_init(&base, key, length);
  for (u32 i = 0; i < 8; i++)
  {
    ipad[i] = base.ipad.h[i];
    opad[i] = base.opad.h[i];
  }
  // SHA update helpers read full aligned blocks, including zero padding.
  u32 salt[32] = {0};
  salt[0] = 0x6d6e656du;
  salt[1] = 0x6f6e6963u;
  salt[2] = 1u;
  sha512_hmac_update(&base, salt, 12);
  sha512_hmac_final(&base);
  for (u32 i = 0; i < 8; i++) first[i] = base.opad.h[i];
}

DECLSPEC void sh_seed_direct(PRIVATE_AS const u8 *mnemonic,
  const u32 length, PRIVATE_AS u64 *seed)
{
  u64 ipad[8], opad[8], carry[8];
  sh_pbkdf2_init(mnemonic, length, ipad, opad, carry);
  for (u32 i = 0; i < 8; i++) seed[i] = carry[i];
  for (u32 round = 1; round < BIP39_PBKDF2_ROUNDS; round++)
  {
    sh_sha512_digest_scalar(ipad, carry);
    sh_sha512_digest_scalar(opad, carry);
    for (u32 i = 0; i < 8; i++) seed[i] ^= carry[i];
  }
}

#if defined(SEEDHUNT_PBKDF2_PAIR2)
DECLSPEC void sh_seed_pair(PRIVATE_AS const u8 *left, const u32 left_len,
  PRIVATE_AS const u8 *right, const u32 right_len,
  PRIVATE_AS u64 *seed0, PRIVATE_AS u64 *seed1)
{
  u64 ip0[8], op0[8], first0[8], ip1[8], op1[8], first1[8];
  sh_pbkdf2_init(left, left_len, ip0, op0, first0);
  sh_pbkdf2_init(right, right_len, ip1, op1, first1);
  ulong2 ipad[8], opad[8], carry[8], seed[8];
  for (u32 i = 0; i < 8; i++)
  {
    ipad[i] = (ulong2)(ip0[i], ip1[i]);
    opad[i] = (ulong2)(op0[i], op1[i]);
    carry[i] = seed[i] = (ulong2)(first0[i], first1[i]);
  }
  for (u32 round = 1; round < BIP39_PBKDF2_ROUNDS; round++)
  {
    sh_sha512_digest_pair(ipad, carry);
    sh_sha512_digest_pair(opad, carry);
    for (u32 i = 0; i < 8; i++) seed[i] ^= carry[i];
  }
  for (u32 i = 0; i < 8; i++) { seed0[i] = seed[i].s0; seed1[i] = seed[i].s1; }
}
#endif
