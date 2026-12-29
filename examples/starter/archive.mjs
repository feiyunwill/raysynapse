// SPDX-License-Identifier: MIT
// Build one ZIP in a new staging file. Keep only the directory and a block of
// the current source, even when an entry or the archive exceeds 4 GiB.
import { closeSync, fstatSync, ftruncateSync, openSync, readSync, writeSync } from 'node:fs';
import { constants, crc32, deflateRawSync } from 'node:zlib';

const block = 1 << 20, large = 0xffffffff;

function extra(fields) {
  if (!fields.length) return Buffer.alloc(0);
  const bytes = Buffer.alloc(4 + 8 * fields.length);
  bytes.writeUInt16LE(1); // ZIP64. Only fields with sentinel values appear here.
  bytes.writeUInt16LE(bytes.length - 4, 2);
  fields.forEach((value, i) => bytes.writeBigUInt64LE(BigInt(value), 4 + 8 * i));
  return bytes;
}

function payload(size, read, start, write) {
  let sum = 0, packed = 0;
  // A sync flush ends on a byte boundary without setting the final block bit.
  // The next compressor starts with an empty dictionary, so no reference can
  // cross that boundary. Only the last block ends the raw DEFLATE stream.
  for (let at = 0; at < size; at += block) {
    const data = read(at, Math.min(block, size - at));
    sum = crc32(data, sum);
    const bytes = deflateRawSync(data, { level: 9,
      finishFlush: at + data.length < size ? constants.Z_SYNC_FLUSH : constants.Z_FINISH });
    if (packed + bytes.length >= size) {
      // Rewind the staged entry. Never write a second copy beside it.
      sum = 0;
      for (let pos = 0; pos < size; pos += block) {
        const raw = read(pos, Math.min(block, size - pos));
        sum = crc32(raw, sum);
        write(start + pos, raw);
      }
      return { sum, packed: size, method: 0 };
    }
    write(start + packed, bytes);
    packed += bytes.length;
  }
  return { sum, packed, method: size ? 8 : 0 };
}

function build(entries, date, write) {
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = (Math.max(0, date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const directory = [];
  let at = 0;
  for (const { name, size, read } of entries) {
    const path = Buffer.from(name, 'utf8');
    const wide = size >= large, far = at >= large;
    const start = at + 30 + path.length + (wide ? 20 : 0);
    const { sum, packed, method } = payload(size, read, start, write);
    const sizes = wide ? [size, packed] : [];
    const localExtra = extra(sizes), centralExtra = far ? extra([...sizes, at]) : localExtra;
    const version = wide || far ? 45 : 20;
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50);
    local.writeUInt16LE(version, 4);
    local.writeUInt16LE(0x800, 6);
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(time, 10);
    local.writeUInt16LE(day, 12);
    local.writeUInt32LE(sum, 14);
    local.writeUInt32LE(wide ? large : packed, 18);
    local.writeUInt32LE(wide ? large : size, 22);
    local.writeUInt16LE(path.length, 26);
    local.writeUInt16LE(localExtra.length, 28);
    write(at, Buffer.concat([local, path, localExtra]));
    const header = Buffer.alloc(46);
    header.writeUInt32LE(0x02014b50);
    header.writeUInt16LE(version, 4);
    local.copy(header, 6, 4);
    header.writeUInt16LE(centralExtra.length, 30);
    header.writeUInt32LE(far ? large : at, 42);
    directory.push(Buffer.concat([header, path, centralExtra]));
    at = start + packed;
  }
  const first = at, count = directory.length;
  for (const entry of directory) {
    write(at, entry);
    at += entry.length;
  }
  const length = at - first;
  if (count >= 0xffff || first >= large || length >= large) {
    const end = Buffer.alloc(56 + 20);
    end.writeUInt32LE(0x06064b50);
    end.writeBigUInt64LE(44n, 4);
    end.writeUInt16LE(45, 12);
    end.writeUInt16LE(45, 14);
    end.writeBigUInt64LE(BigInt(count), 24);
    end.writeBigUInt64LE(BigInt(count), 32);
    end.writeBigUInt64LE(BigInt(length), 40);
    end.writeBigUInt64LE(BigInt(first), 48);
    end.writeUInt32LE(0x07064b50, 56);
    end.writeBigUInt64LE(BigInt(at), 64);
    end.writeUInt32LE(1, 72);
    write(at, end);
    at += end.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50);
  end.writeUInt16LE(Math.min(count, 0xffff), 8);
  end.writeUInt16LE(Math.min(count, 0xffff), 10);
  end.writeUInt32LE(Math.min(length, large), 12);
  end.writeUInt32LE(Math.min(first, large), 16);
  write(at, end);
  return at + end.length;
}

// Small in-memory callers pass [{name, data}]. Packaging uses the file sink below.
export function zip(entries, date = new Date()) {
  const pieces = [];
  const sources = entries.map(({ name, data }) => ({ name, size: data.length,
    read: (at, length) => data.subarray(at, at + length) }));
  const size = build(sources, date, (at, bytes) => pieces.push({ at, bytes }));
  const result = Buffer.alloc(size);
  for (const { at, bytes } of pieces) result.set(bytes, at);
  return result;
}

function* sources(files) {
  const buffer = Buffer.allocUnsafe(block);
  for (const { name, path } of files) {
    const fd = openSync(path, 'r');
    try {
      const { size } = fstatSync(fd);
      yield { name, size, read(at, length) {
        let done = 0;
        while (done < length) {
          const n = readSync(fd, buffer, done, length - done, at + done);
          if (!n) throw Error('Unexpected end of ' + path);
          done += n;
        }
        return buffer.subarray(0, length);
      } };
    } finally {
      closeSync(fd);
    }
  }
}

export function writeZip(file, files) {
  const fd = openSync(file, 'wx');
  try {
    const length = build(sources(files), new Date(), (at, bytes) => {
      let done = 0;
      while (done < bytes.length) {
        const n = writeSync(fd, bytes, done, bytes.length - done, at + done);
        if (!n) throw Error('Short write to ' + file);
        done += n;
      }
    });
    ftruncateSync(fd, length);
  } finally {
    closeSync(fd);
  }
}
