// SHA/BIP32/secp256k1 primitives: hashcat, MIT (see THIRD_PARTY_NOTICES.md).
// Fixed-base table: entry (position, digit) is digit * 16^position * G.
#include "inc_vendor.h"
#include "inc_types.h"
#include "inc_platform.cl"
#include "inc_common.cl"
#include "inc_hash_sha256.cl"
#include "inc_hash_sha512.cl"
#include "inc_hash_ripemd160.cl"
#include "inc_bitcoin_address.cl"
#define point_mul_xy baseline_point_mul_xy
#include "inc_ecc_secp256k1.cl"
#undef point_mul_xy
DECLSPEC void point_mul_xy(PRIVATE_AS u32 *x, PRIVATE_AS u32 *y,
  PRIVATE_AS const u32 *k, SECP256K1_TMPS_TYPE const secp256k1_t *tmps)
{
  const u32 *table = (const u32 *)tmps;
  u32 z[8] = {0};
  u32 ready = 0;
  for (u32 pos = 0; pos < 64; pos++)
  {
    const u32 digit = (k[pos / 8] >> ((pos % 8) * 4)) & 15;
    if (digit == 0) continue;
    const u32 offset = (pos * 15 + digit - 1) * 16;
    u32 px[8], py[8];
    for (u32 i = 0; i < 8; i++)
    {
      px[i] = table[offset + i];
      py[i] = table[offset + 8 + i];
    }
    if (!ready)
    {
      for (u32 i = 0; i < 8; i++) { x[i] = px[i]; y[i] = py[i]; }
      z[0] = 1;
      ready = 1;
    }
    else point_add(x, y, z, px, py);
  }
  point_to_affine(x, y, z);
}
#include "inc_bip39.cl"
DECLSPEC u32 bip39s_checksum_ok (PRIVATE_AS const u32 *word_idx, const u32 word_cnt)
{
  const u32 cs_bits = word_cnt / 3;

  // The entropy is the bit stream without its checksum tail: 128 bits for 12 words up to 256 for
  // 24. Writing past it overflows ent and feeds the checksum bits into the hash.

  const u32 ent_len = (word_cnt * 11 - cs_bits) / 8;

  u32 acc = 0;
  u32 nbits = 0;

  PRIVATE_AS u8 ent[32];

  u32 nout = 0;

  for (u32 i = 0; i < word_cnt; i++)
  {
    acc = (acc << 11) | word_idx[i];
    nbits += 11;

    while ((nbits >= 8) && (nout < ent_len))
    {
      nbits -= 8;

      ent[nout] = (u8) (acc >> nbits);

      nout++;
    }
  }

  const u32 cs_got = acc & ((1u << cs_bits) - 1u);

  PRIVATE_AS u32 ent_words[8];

  bip39_bytes_to_words_be (ent, nout, ent_words, 8);

  sha256_ctx_t ctx;

  sha256_init (&ctx);
  sha256_update (&ctx, ent_words, nout);
  sha256_final (&ctx);

  const u32 cs_want = (ctx.h[0] >> 24) >> (8 - cs_bits);

  return (cs_got == cs_want) ? 1 : 0;
}

// Fixed-digest HMAC from hashcat inc_pbkdf2.cl (MIT).
DECLSPEC void pbkdf2_sha512_run (PRIVATE_AS const u64 *ipad, PRIVATE_AS const u64 *opad, PRIVATE_AS u64 *dgst)
{
  u32 w0[4];
  u32 w1[4];
  u32 w2[4];
  u32 w3[4];
  u32 w4[4];
  u32 w5[4];
  u32 w6[4];
  u32 w7[4];

  w0[0] = h32_from_64_S (dgst[0]);
  w0[1] = l32_from_64_S (dgst[0]);
  w0[2] = h32_from_64_S (dgst[1]);
  w0[3] = l32_from_64_S (dgst[1]);
  w1[0] = h32_from_64_S (dgst[2]);
  w1[1] = l32_from_64_S (dgst[2]);
  w1[2] = h32_from_64_S (dgst[3]);
  w1[3] = l32_from_64_S (dgst[3]);
  w2[0] = h32_from_64_S (dgst[4]);
  w2[1] = l32_from_64_S (dgst[4]);
  w2[2] = h32_from_64_S (dgst[5]);
  w2[3] = l32_from_64_S (dgst[5]);
  w3[0] = h32_from_64_S (dgst[6]);
  w3[1] = l32_from_64_S (dgst[6]);
  w3[2] = h32_from_64_S (dgst[7]);
  w3[3] = l32_from_64_S (dgst[7]);
  w4[0] = 0x80000000;
  w4[1] = 0;
  w4[2] = 0;
  w4[3] = 0;
  w5[0] = 0;
  w5[1] = 0;
  w5[2] = 0;
  w5[3] = 0;
  w6[0] = 0;
  w6[1] = 0;
  w6[2] = 0;
  w6[3] = 0;
  w7[0] = 0;
  w7[1] = 0;
  w7[2] = 0;
  w7[3] = (128 + 64) * 8;

  for (u32 i = 0; i < 8; i++) dgst[i] = ipad[i];

  sha512_transform (w0, w1, w2, w3, w4, w5, w6, w7, dgst);

  w0[0] = h32_from_64_S (dgst[0]);
  w0[1] = l32_from_64_S (dgst[0]);
  w0[2] = h32_from_64_S (dgst[1]);
  w0[3] = l32_from_64_S (dgst[1]);
  w1[0] = h32_from_64_S (dgst[2]);
  w1[1] = l32_from_64_S (dgst[2]);
  w1[2] = h32_from_64_S (dgst[3]);
  w1[3] = l32_from_64_S (dgst[3]);
  w2[0] = h32_from_64_S (dgst[4]);
  w2[1] = l32_from_64_S (dgst[4]);
  w2[2] = h32_from_64_S (dgst[5]);
  w2[3] = l32_from_64_S (dgst[5]);
  w3[0] = h32_from_64_S (dgst[6]);
  w3[1] = l32_from_64_S (dgst[6]);
  w3[2] = h32_from_64_S (dgst[7]);
  w3[3] = l32_from_64_S (dgst[7]);

  for (u32 i = 0; i < 8; i++) dgst[i] = opad[i];

  sha512_transform (w0, w1, w2, w3, w4, w5, w6, w7, dgst);
}


DECLSPEC void bip39s_pbkdf2_seed (PRIVATE_AS const u8 *mnemonic_bytes, const u32 mnemonic_len, PRIVATE_AS u64 *seed)
{
  PRIVATE_AS u32 key_words[56];

  bip39_bytes_to_words_be (mnemonic_bytes, mnemonic_len, key_words, 56);

  sha512_hmac_ctx_t ctx_base;

  sha512_hmac_init (&ctx_base, key_words, mnemonic_len);

  // salt is "mnemonic" followed by the block index 1

  const u8 prefix[BIP39_SALT_PREFIX_LEN] = { 'm', 'n', 'e', 'm', 'o', 'n', 'i', 'c' };

  PRIVATE_AS u8 salt_bytes[BIP39_SALT_PREFIX_LEN + 4];

  for (u32 i = 0; i < BIP39_SALT_PREFIX_LEN; i++)
  {
    salt_bytes[i] = prefix[i];
  }

  salt_bytes[BIP39_SALT_PREFIX_LEN + 0] = 0;
  salt_bytes[BIP39_SALT_PREFIX_LEN + 1] = 0;
  salt_bytes[BIP39_SALT_PREFIX_LEN + 2] = 0;
  salt_bytes[BIP39_SALT_PREFIX_LEN + 3] = 1;

  PRIVATE_AS u32 salt_words[4];

  bip39_bytes_to_words_be (salt_bytes, BIP39_SALT_PREFIX_LEN + 4, salt_words, 4);

  sha512_hmac_ctx_t ctx = ctx_base;

  sha512_hmac_update (&ctx, salt_words, BIP39_SALT_PREFIX_LEN + 4);
  sha512_hmac_final (&ctx);

  PRIVATE_AS u64 carry[8];

  for (u32 i = 0; i < 8; i++)
  {
    carry[i] = ctx.opad.h[i];
    seed[i]  = ctx.opad.h[i];
  }

  for (u32 round = 1; round < BIP39_PBKDF2_ROUNDS; round++)
  {
    pbkdf2_sha512_run(ctx_base.ipad.h, ctx_base.opad.h, carry);
    for (u32 i = 0; i < 8; i++) seed[i] ^= carry[i];
  }
}

#if defined(SEEDHUNT_PBKDF2_DIRECT64) || defined(SEEDHUNT_PBKDF2_PAIR2) || defined(SEEDHUNT_PBKDF2_SPLIT64)
#include "pbkdf2_experimental.cl"
#endif

// ===== Keccak-256 (Ethereum, 0x01 padding) =====
CONSTANT_VK u64a ETH_KRC[24] = {
 0x0000000000000001UL,0x0000000000008082UL,0x800000000000808aUL,0x8000000080008000UL,
 0x000000000000808bUL,0x0000000080000001UL,0x8000000080008081UL,0x8000000000008009UL,
 0x000000000000008aUL,0x0000000000000088UL,0x0000000080008009UL,0x000000008000000aUL,
 0x000000008000808bUL,0x800000000000008bUL,0x8000000000008089UL,0x8000000000008003UL,
 0x8000000000008002UL,0x8000000000000080UL,0x000000000000800aUL,0x800000008000000aUL,
 0x8000000080008081UL,0x8000000000008080UL,0x0000000080000001UL,0x8000000080008008UL };
CONSTANT_VK u32 ETH_KROT[24]={1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
CONSTANT_VK u32 ETH_KPIL[24]={10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};

DECLSPEC u64 eth_rotl64(const u64 x, const u32 n){ return (x<<n)|(x>>(64-n)); }
DECLSPEC void eth_keccakf(PRIVATE_AS u64 *st){
  for(u32 r=0;r<24;r++){
    u64 bc[5];
    for(u32 i=0;i<5;i++) bc[i]=st[i]^st[i+5]^st[i+10]^st[i+15]^st[i+20];
    for(u32 i=0;i<5;i++){ u64 t=bc[(i+4)%5]^eth_rotl64(bc[(i+1)%5],1); for(u32 j=0;j<25;j+=5) st[j+i]^=t; }
    u64 t=st[1];
    for(u32 i=0;i<24;i++){ u32 j=ETH_KPIL[i]; u64 tmp=st[j]; st[j]=eth_rotl64(t,ETH_KROT[i]); t=tmp; }
    for(u32 j=0;j<25;j+=5){ u64 s0=st[j],s1=st[j+1],s2=st[j+2],s3=st[j+3],s4=st[j+4];
      st[j]=s0^((~s1)&s2); st[j+1]=s1^((~s2)&s3); st[j+2]=s2^((~s3)&s4); st[j+3]=s3^((~s4)&s0); st[j+4]=s4^((~s0)&s1);}
    st[0]^=ETH_KRC[r];
  }
}
DECLSPEC void eth_keccak256_64(PRIVATE_AS const u8 *in, PRIVATE_AS u8 *out){
  u64 st[25]; for(u32 i=0;i<25;i++) st[i]=0;
  for(u32 i=0;i<64;i++) st[i>>3]|=((u64)in[i])<<(8*(i&7));
  st[8]^=(u64)0x01UL;
  st[16]^=((u64)0x80UL)<<56;
  eth_keccakf(st);
  for(u32 i=0;i<32;i++) out[i]=(u8)(st[i>>3]>>(8*(i&7)));
}

DECLSPEC u32 eth_build_mnemonic(PRIVATE_AS const u32 *word_idx, GLOBAL_AS const u8 *wb, GLOBAL_AS const u8 *wl, PRIVATE_AS u8 *out){
  u32 p=0;
  for(u32 i=0;i<12;i++){ u32 idx=word_idx[i]; u32 L=wl[idx];
    for(u32 j=0;j<L;j++) out[p++]=wb[idx*8+j];
    if(i<11) out[p++]=0x20; }
  return p;
}

KERNEL_FQ void init_preg(GLOBAL_AS u32 *g)
{
  secp256k1_t p; set_precomputed_basepoint_g(&p);
  const u32 gid = get_global_id(0);
  if (gid >= 64 * 15) return;
  const u32 pos = gid / 15, digit = gid % 15 + 1;
  u32 k[8] = {0}, x[8], y[8];
  k[pos / 8] = digit << ((pos % 8) * 4);
  baseline_point_mul_xy(x, y, k, &p);
  for (u32 i = 0; i < 8; i++)
  {
    g[gid * 16 + i] = x[i];
    g[gid * 16 + 8 + i] = y[i];
  }
}

#ifndef SEEDHUNT_UNKNOWN_CNT
#define SEEDHUNT_UNKNOWN_CNT 4
#endif
#if SEEDHUNT_UNKNOWN_CNT < 1 || SEEDHUNT_UNKNOWN_CNT > 5
#error "SEEDHUNT_UNKNOWN_CNT must be in 1..5"
#endif

// upos holds SEEDHUNT_UNKNOWN_CNT positions; N packs one 11-bit word index each.
DECLSPEC void eth_apply_unknown (PRIVATE_AS u32 *idx, GLOBAL_AS const u32 *known_idx,
  GLOBAL_AS const u32 *upos, const u64 N)
{
  for (u32 i = 0; i < 12; i++) idx[i] = known_idx[i];
  for (u32 j = 0; j < SEEDHUNT_UNKNOWN_CNT; j++) idx[upos[j]] = (u32)((N >> (11 * j)) & 2047);
}

KERNEL_FQ void eth_filter(const u64 base, const u64 cnt,
  GLOBAL_AS const u32 *known_idx, GLOBAL_AS const u32 *upos,
  GLOBAL_AS u64 *cand, volatile GLOBAL_AS u32 *counter, const u32 maxc,
  volatile GLOBAL_AS u32 *out)
{
  const u64 gid = get_global_id(0); if (gid >= cnt) return;
  const u64 N = base + gid;
  u32 word_idx[12];
  eth_apply_unknown (word_idx, known_idx, upos, N);
  if (bip39s_checksum_ok(word_idx, 12) == 0) return;
  u32 i = atomic_add((volatile GLOBAL_AS u32 *)counter, 1u);
  if (i < maxc) cand[i] = N;
  else atomic_or(out + 3, 1u);
}

KERNEL_FQ void eth_seed(GLOBAL_AS const u8 *wb, GLOBAL_AS const u8 *wl,
  GLOBAL_AS const u32 *known_idx, GLOBAL_AS const u32 *upos,
  GLOBAL_AS const u64 *candlist, GLOBAL_AS const u32 *ncand_buf,
  GLOBAL_AS u64 *seeds)
{
  const u64 gid = get_global_id(0);
  if (gid >= (u64)ncand_buf[0]) return;
  const u64 N = candlist[gid];
  u32 word_idx[12];
  eth_apply_unknown (word_idx, known_idx, upos, N);
  u8 mnem[216]; u32 mlen=eth_build_mnemonic(word_idx,wb,wl,mnem);
  u64 seed[8]; for(u32 i=0;i<8;i++) seed[i]=0;
#ifdef SEEDHUNT_PBKDF2_DIRECT64
  sh_seed_direct(mnem,mlen,seed);
#else
  bip39s_pbkdf2_seed(mnem,mlen,seed);
#endif
  for (u32 i = 0; i < 8; i++) seeds[gid * 8 + i] = seed[i];
}
#ifdef SEEDHUNT_PBKDF2_PAIR2
KERNEL_FQ void eth_seed_pair(GLOBAL_AS const u8 *wb, GLOBAL_AS const u8 *wl,
  GLOBAL_AS const u32 *known_idx, GLOBAL_AS const u32 *upos,
  GLOBAL_AS const u64 *candlist, GLOBAL_AS const u32 *ncand_buf,
  GLOBAL_AS u64 *seeds)
{
  const u64 first = get_global_id(0) * 2;
  const u64 count = ncand_buf[0];
  if (first >= count) return;
  u8 words0[108], words1[108];
  u32 lengths[2];
  for (u32 lane = 0; lane < 2; lane++)
  {
    const u64 N = candlist[first + ((first + lane < count) ? lane : 0)];
    u32 idx[12];
    eth_apply_unknown (idx, known_idx, upos, N);
    lengths[lane] = eth_build_mnemonic(idx, wb, wl, lane ? words1 : words0);
  }
  u64 seed0[8], seed1[8];
  sh_seed_pair(words0, lengths[0], words1, lengths[1], seed0, seed1);
  for (u32 i = 0; i < 8; i++)
  {
    seeds[first * 8 + i] = seed0[i];
    if (first + 1 < count) seeds[(first + 1) * 8 + i] = seed1[i];
  }
}
#endif

#ifdef SEEDHUNT_PBKDF2_SPLIT64
KERNEL_FQ void eth_seed_init(GLOBAL_AS const u8 *wb, GLOBAL_AS const u8 *wl,
  GLOBAL_AS const u32 *known_idx, GLOBAL_AS const u32 *upos,
  GLOBAL_AS const u64 *candlist, GLOBAL_AS const u32 *ncand_buf,
  GLOBAL_AS u64 *state, const u32 stride)
{
  const u32 gid = get_global_id(0);
  if (gid >= ncand_buf[0]) return;
  const u64 N = candlist[gid];
  u32 idx[12];
  eth_apply_unknown (idx, known_idx, upos, N);
  u8 words[108];
  const u32 length = eth_build_mnemonic(idx, wb, wl, words);
  u64 ipad[8], opad[8], carry[8];
  sh_pbkdf2_init(words, length, ipad, opad, carry);
  for (u32 i = 0; i < 8; i++)
  {
    state[(i +  0) * (u64)stride + gid] = ipad[i];
    state[(i +  8) * (u64)stride + gid] = opad[i];
    state[(i + 16) * (u64)stride + gid] = carry[i];
    state[(i + 24) * (u64)stride + gid] = carry[i];
  }
}

KERNEL_FQ void eth_seed_loop(GLOBAL_AS const u32 *ncand_buf,
  GLOBAL_AS u64 *state, GLOBAL_AS u64 *seeds, const u32 stride,
  const u32 rounds, const u32 final)
{
  const u32 gid = get_global_id(0);
  if (gid >= ncand_buf[0]) return;
  u64 ipad[8], opad[8], carry[8], acc[8];
  for (u32 i = 0; i < 8; i++)
  {
    ipad[i] = state[(i +  0) * (u64)stride + gid];
    opad[i] = state[(i +  8) * (u64)stride + gid];
    carry[i] = state[(i + 16) * (u64)stride + gid];
    acc[i] = state[(i + 24) * (u64)stride + gid];
  }
  for (u32 round = 0; round < rounds; round++)
  {
    sh_sha512_digest_scalar(ipad, carry);
    sh_sha512_digest_scalar(opad, carry);
    for (u32 i = 0; i < 8; i++) acc[i] ^= carry[i];
  }
  for (u32 i = 0; i < 8; i++)
  {
    if (final) seeds[(u64)gid * 8 + i] = acc[i];
    else
    {
      state[(i + 16) * (u64)stride + gid] = carry[i];
      state[(i + 24) * (u64)stride + gid] = acc[i];
    }
  }
}
#endif

KERNEL_FQ void eth_search(GLOBAL_AS const u64 *candlist,
  GLOBAL_AS const u32 *ncand_buf, GLOBAL_AS const u8 *target20,
  GLOBAL_AS secp256k1_t *preG, GLOBAL_AS const u64 *seeds,
  GLOBAL_AS u32 *out, GLOBAL_AS u8 *dbg, const u32 dbg_on)
{
  const u64 gid=get_global_id(0);
  if(gid>=(u64)ncand_buf[0]) return;
  const u64 N=candlist[gid];
  u64 seed[8];
  for (u32 i = 0; i < 8; i++) seed[i] = seeds[gid * 8 + i];
  u64 master[8]; for(u32 i=0;i<8;i++) master[i]=0;
  bip39_derive_bip32_master(seed,master);
  u8 master_bytes[64]; bip39_u64_to_bytes_be(master,master_bytes);
  u8 key_bytes[32],chain_bytes[32];
  for(u32 i=0;i<32;i++){key_bytes[i]=master_bytes[i];chain_bytes[i]=master_bytes[32+i];}
  u32 key_le[8]; bip39_bytes_be32_to_words_le(key_bytes,key_le);
  u8 ad[32];
  u32 path[5]; path[0]=44u|0x80000000u; path[1]=60u|0x80000000u; path[2]=0x80000000u; path[3]=0u; path[4]=0u;
  u32 ok=1;
  for(u32 i=0;i<5;i++){ if(bip39_bip32_child(path[i],key_le,key_bytes,chain_bytes,preG)==0){ok=0;break;} }
  if(ok==0 && dbg_on==0) return;
  u32 x[8],y[8]; point_mul_xy(x,y,key_le,preG);
  u8 pub[64];
  for(u32 i=0;i<8;i++){ u32 xi=x[7-i],yi=y[7-i];
    pub[i*4]=(u8)(xi>>24);pub[i*4+1]=(u8)(xi>>16);pub[i*4+2]=(u8)(xi>>8);pub[i*4+3]=(u8)xi;
    pub[32+i*4]=(u8)(yi>>24);pub[32+i*4+1]=(u8)(yi>>16);pub[32+i*4+2]=(u8)(yi>>8);pub[32+i*4+3]=(u8)yi; }
  eth_keccak256_64(pub,ad);
  if(dbg_on && gid==0){
    u8 sb[64]; bip39_u64_to_bytes_be(seed,sb);
    for(u32 i=0;i<64;i++) dbg[i]=sb[i];
    for(u32 i=0;i<32;i++) dbg[64+i]=key_bytes[i];
    for(u32 i=0;i<64;i++) dbg[96+i]=pub[i];
    for(u32 i=0;i<32;i++) dbg[160+i]=ad[i];
  }
  u32 match=1; for(u32 i=0;i<20;i++){ if(ad[12+i]!=target20[i]){match=0;break;} }
  if (match && atomic_cmpxchg((volatile GLOBAL_AS u32 *)out, 0u, 1u) == 0u)
  { out[1]=(u32)(N&0xffffffffUL); out[2]=(u32)(N>>32); }
}
